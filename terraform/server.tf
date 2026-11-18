# Fixed public address, so DNS and certificates survive replacing the instance.
resource "aws_eip" "app" {
  domain = "vpc"
}

locals {
  domain = var.domain != "" ? var.domain : "${replace(aws_eip.app.public_ip, ".", "-")}.nip.io"
}

# The data disk is separate from the instance: replacing or rebuilding the server keeps every document and account.
resource "aws_ebs_volume" "data" {
  availability_zone = aws_subnet.public.availability_zone
  size              = var.data_volume_gb
  type              = "gp3"
  encrypted         = true
  tags              = { Name = "rag-one-shot-data", Backup = "daily" }
}

resource "aws_instance" "app" {
  ami                    = data.aws_ssm_parameter.ami.value
  instance_type          = var.instance_type
  subnet_id              = aws_subnet.public.id
  vpc_security_group_ids = [aws_security_group.web.id]
  iam_instance_profile   = aws_iam_instance_profile.instance.name

  user_data = templatefile("${path.module}/user_data.sh.tftpl", {
    region         = var.region
    volume_id      = replace(aws_ebs_volume.data.id, "-", "") # how a Nitro instance names the disk under /dev/disk/by-id
    domain         = local.domain
    signup_closed  = var.signup_closed
    app_image      = "${aws_ecr_repository.app.repository_url}:latest"
    ecr_registry   = split("/", aws_ecr_repository.app.repository_url)[0]
    jwt_param      = aws_ssm_parameter.jwt_secret.name
    deepseek_param = aws_ssm_parameter.deepseek_key.name
    qdrant_param   = aws_ssm_parameter.qdrant_key.name
    vector_backend = var.vector_backend
    compose_b64    = base64encode(file("${path.module}/../docker-compose.yml"))
    caddyfile_b64  = base64encode(file("${path.module}/../Caddyfile"))
  })
  user_data_replace_on_change = true # a changed boot script or compose file means a fresh server; the data disk and address carry over

  metadata_options {
    http_tokens = "required" # IMDSv2 only
  }

  root_block_device {
    volume_type = "gp3"
    volume_size = var.root_volume_gb
    encrypted   = true
  }

  tags = { Name = "rag-one-shot" }

  lifecycle {
    ignore_changes = [ami] # a newer Amazon Linux image must not silently replace a running server
  }
}

resource "aws_volume_attachment" "data" {
  device_name                    = "/dev/sdf"
  volume_id                      = aws_ebs_volume.data.id
  instance_id                    = aws_instance.app.id
  stop_instance_before_detaching = true # never pull a mounted disk out from under a running database
}

resource "aws_eip_association" "app" {
  instance_id   = aws_instance.app.id
  allocation_id = aws_eip.app.id
}

# ---------- backups: a snapshot of the data disk every night, the last 7 kept ----------
# The snapshot is crash-consistent (like pulling the plug); SQLite and Chroma recover from that.

resource "aws_iam_role" "snapshots" {
  name = "rag-one-shot-snapshots"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "dlm.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

resource "aws_iam_role_policy_attachment" "snapshots" {
  role       = aws_iam_role.snapshots.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AWSDataLifecycleManagerServiceRole"
}

resource "aws_dlm_lifecycle_policy" "data" {
  description        = "Nightly snapshot of the rag-one-shot data disk"
  execution_role_arn = aws_iam_role.snapshots.arn
  state              = "ENABLED"

  policy_details {
    resource_types = ["VOLUME"]
    target_tags    = { Backup = "daily" }
    schedule {
      name = "nightly"
      create_rule {
        interval      = 24
        interval_unit = "HOURS"
        times         = ["03:00"]
      }
      retain_rule {
        count = 7
      }
      copy_tags = true
    }
  }
}

# ---------- cost alert (warns only) ----------

resource "aws_budgets_budget" "monthly" {
  name         = "rag-one-shot-monthly"
  budget_type  = "COST"
  limit_amount = tostring(var.monthly_budget_usd)
  limit_unit   = "USD"
  time_unit    = "MONTHLY"

  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 80
    threshold_type             = "PERCENTAGE"
    notification_type          = "ACTUAL"
    subscriber_email_addresses = [var.budget_email]
  }
  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 100
    threshold_type             = "PERCENTAGE"
    notification_type          = "FORECASTED"
    subscriber_email_addresses = [var.budget_email]
  }
}
