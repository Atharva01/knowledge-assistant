terraform {
  required_version = ">= 1.6"
  required_providers {
    aws    = { source = "hashicorp/aws", version = "~> 6.0" }
    random = { source = "hashicorp/random", version = "~> 3.6" }
  }
}

provider "aws" {
  region = var.region
  default_tags {
    tags = { Project = "rag-one-shot" }
  }
}

data "aws_availability_zones" "available" {
  state = "available"
}

# Amazon Linux 2023, the newest image at the time of the first apply (ignore_changes on the instance keeps it from being replaced later)
data "aws_ssm_parameter" "ami" {
  name = "/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64"
}

# ---------- network: one VPC, one public subnet, web ports only. No SSH: use Session Manager (see outputs). ----------

resource "aws_vpc" "main" {
  cidr_block           = "10.20.0.0/16"
  enable_dns_hostnames = true
  tags                 = { Name = "rag-one-shot" }
}

resource "aws_internet_gateway" "main" {
  vpc_id = aws_vpc.main.id
}

resource "aws_subnet" "public" {
  vpc_id                  = aws_vpc.main.id
  cidr_block              = "10.20.1.0/24"
  availability_zone       = data.aws_availability_zones.available.names[0]
  map_public_ip_on_launch = true
  tags                    = { Name = "rag-one-shot-public" }
}

resource "aws_route_table" "public" {
  vpc_id = aws_vpc.main.id
  route {
    cidr_block = "0.0.0.0/0"
    gateway_id = aws_internet_gateway.main.id
  }
}

resource "aws_route_table_association" "public" {
  subnet_id      = aws_subnet.public.id
  route_table_id = aws_route_table.public.id
}

resource "aws_security_group" "web" {
  name        = "rag-one-shot-web"
  description = "HTTP and HTTPS in, anything out"
  vpc_id      = aws_vpc.main.id

  ingress {
    description = "HTTP (Caddy redirects to HTTPS and answers certificate challenges)"
    from_port   = 80
    to_port     = 80
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }
  ingress {
    description = "HTTPS"
    from_port   = 443
    to_port     = 443
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }
  ingress {
    description = "HTTP/3"
    from_port   = 443
    to_port     = 443
    protocol    = "udp"
    cidr_blocks = ["0.0.0.0/0"]
  }
  egress {
    description = "DeepSeek, Hugging Face, ECR, certificate authority, updates"
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

# ---------- secrets: SSM Parameter Store (encrypted); the instance reads them at start-up ----------

resource "random_password" "jwt" {
  length  = 64
  special = false
}

resource "aws_ssm_parameter" "jwt_secret" {
  name  = "/rag-one-shot/jwt-secret"
  type  = "SecureString"
  value = random_password.jwt.result # note: this value is also in the Terraform state file, which therefore must stay private
}

# The key between the app and the Qdrant container (see docker-compose.yml). Like the JWT secret it is also in the state file.
resource "random_password" "qdrant" {
  length  = 64
  special = false
}

resource "aws_ssm_parameter" "qdrant_key" {
  name  = "/rag-one-shot/qdrant-api-key"
  type  = "SecureString"
  value = random_password.qdrant.result
}

# Only a placeholder is created here, so the real key never enters the Terraform state. Set it once with:
#   aws ssm put-parameter --name /rag-one-shot/deepseek-api-key --type SecureString --overwrite --value sk-...
resource "aws_ssm_parameter" "deepseek_key" {
  name  = "/rag-one-shot/deepseek-api-key"
  type  = "SecureString"
  value = "CHANGE_ME"
  lifecycle {
    ignore_changes = [value]
  }
}

# ---------- container registry ----------

resource "aws_ecr_repository" "app" {
  name                 = "rag-one-shot"
  force_delete         = true # `terraform destroy` removes the images too
  image_tag_mutability = "MUTABLE"
  image_scanning_configuration {
    scan_on_push = true
  }
}

resource "aws_ecr_lifecycle_policy" "app" {
  repository = aws_ecr_repository.app.name
  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "Keep only the 3 newest superseded (untagged) images"
      selection    = { tagStatus = "untagged", countType = "imageCountMoreThan", countNumber = 3 }
      action       = { type = "expire" }
    }]
  })
}

# ---------- the instance's permissions: pull images, read its own secrets, be managed through SSM ----------

resource "aws_iam_role" "instance" {
  name = "rag-one-shot-instance"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "ec2.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

resource "aws_iam_role_policy_attachment" "ssm" {
  role       = aws_iam_role.instance.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore" # Session Manager shell and Run Command, instead of SSH
}

resource "aws_iam_role_policy_attachment" "ecr" {
  role       = aws_iam_role.instance.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonEC2ContainerRegistryReadOnly"
}

resource "aws_iam_role_policy" "secrets" {
  name = "read-own-secrets"
  role = aws_iam_role.instance.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = "ssm:GetParameter"
      Resource = [aws_ssm_parameter.jwt_secret.arn, aws_ssm_parameter.deepseek_key.arn, aws_ssm_parameter.qdrant_key.arn]
    }]
  })
}

resource "aws_iam_instance_profile" "instance" {
  name = "rag-one-shot-instance"
  role = aws_iam_role.instance.name
}
