output "url" {
  description = "Where the app will be reachable once the image is pushed"
  value       = "https://${local.domain}"
}

output "public_ip" {
  description = "Point your own domain's A record here (only if you set var.domain)"
  value       = aws_eip.app.public_ip
}

output "region" {
  value = var.region
}

output "instance_id" {
  value = aws_instance.app.id
}

output "ecr_repository_url" {
  value = aws_ecr_repository.app.repository_url
}

output "deepseek_key_command" {
  description = "Run this once, with your key, then run deploy/deploy.sh (or /opt/app/update.sh on the server)"
  value       = "aws ssm put-parameter --region ${var.region} --name ${aws_ssm_parameter.deepseek_key.name} --type SecureString --overwrite --value <your key>"
}

output "shell_command" {
  description = "A shell on the server, no SSH needed"
  value       = "aws ssm start-session --region ${var.region} --target ${aws_instance.app.id}"
}
