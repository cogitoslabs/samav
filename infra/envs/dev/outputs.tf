output "env" {
  description = "Deployed SAMAV environment."
  value       = var.env
}

output "aws_region" {
  description = "AWS region of this environment."
  value       = var.aws_region
}

output "mlops_bucket_name" {
  description = "Environment-isolated encrypted MLOps S3 bucket name."
  value       = module.storage.mlops_bucket_name
}

output "mlops_bucket_arn" {
  description = "Environment-isolated encrypted MLOps S3 bucket ARN."
  value       = module.storage.mlops_bucket_arn
}

output "kms_key_arn" {
  description = "ARN of the environment KMS key."
  value       = module.storage.kms_key_arn
}

output "ec2_instance_id" {
  description = "Instance ID of the MLflow + PostgreSQL EC2 host."
  value       = module.control_plane.ec2_instance_id
}

output "security_group_id" {
  description = "Security group ID of the control-plane host."
  value       = module.control_plane.security_group_id
}

output "budget_topic_arn" {
  description = "SNS topic ARN for AWS Budget notifications."
  value       = module.control_plane.budget_topic_arn
}

output "spot_worker_role_name" {
  description = "Name of the least-privilege Spot GPU worker IAM role."
  value       = module.compute_iam.spot_worker_role_name
}

output "spot_worker_role_arn" {
  description = "ARN of the least-privilege Spot GPU worker IAM role."
  value       = module.compute_iam.spot_worker_role_arn
}

output "spot_worker_instance_profile_arn" {
  description = "ARN of the Spot GPU worker EC2 instance profile."
  value       = module.compute_iam.spot_worker_instance_profile_arn
}

output "spot_worker_passrole_policy_arn" {
  description = "ARN of the optional customer-managed iam:PassRole policy for Spot workers."
  value       = module.compute_iam.spot_worker_passrole_policy_arn
}
