output "spot_worker_role_name" {
  description = "Name of the least-privilege Spot GPU worker IAM role (and matching instance profile)."
  value       = aws_iam_role.spot_worker.name
}

output "spot_worker_role_arn" {
  description = "ARN of the least-privilege Spot GPU worker IAM role."
  value       = aws_iam_role.spot_worker.arn
}

output "spot_worker_instance_profile_arn" {
  description = "ARN of the Spot GPU worker EC2 instance profile."
  value       = aws_iam_instance_profile.spot_worker.arn
}

output "spot_worker_passrole_policy_arn" {
  description = "ARN of the optional customer-managed iam:PassRole policy for SkyPilot controllers or developers."
  value       = aws_iam_policy.spot_worker_passrole.arn
}
