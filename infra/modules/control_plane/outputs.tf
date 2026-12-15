output "ec2_instance_id" {
  description = "Instance ID of the stoppable MLflow + PostgreSQL EC2 control-plane host."
  value       = aws_instance.control_plane.id
}

output "security_group_id" {
  description = "ID of the zero-ingress control-plane security group."
  value       = aws_security_group.control_plane.id
}

output "iam_role_arn" {
  description = "ARN of the control-plane EC2 IAM role."
  value       = aws_iam_role.control_plane.arn
}

output "budget_topic_arn" {
  description = "ARN of the KMS-encrypted SNS topic receiving AWS Budget alerts."
  value       = aws_sns_topic.budget_alerts.arn
}
