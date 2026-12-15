variable "env" {
  description = "SAMAV environment identifier."
  type        = string
}

variable "aws_region" {
  description = "AWS region for the environment stack."
  type        = string
  default     = "ap-south-1"
}

variable "shared_raw_bucket_arn" {
  description = "ARN of the shared raw dataset bucket from infra/bootstrap."
  type        = string
}

variable "bootstrap_kms_key_arn" {
  description = "ARN of the bootstrap KMS key from infra/bootstrap."
  type        = string
}

variable "instance_type" {
  description = "EC2 instance type for the control-plane host."
  type        = string
  default     = "t4g.medium"
}

variable "ebs_volume_size_gb" {
  description = "Root EBS gp3 volume size in GiB."
  type        = number
  default     = 100
}

variable "monthly_budget_limit_usd" {
  description = "Monthly AWS Budgets threshold in USD."
  type        = string
  default     = "200"
}

variable "enable_deletion_protection" {
  description = "Enable S3/EBS/EC2 deletion protection."
  type        = bool
  default     = true
}

variable "vpc_id" {
  description = "Optional VPC ID (null uses default VPC)."
  type        = string
  default     = null
  nullable    = true
}

variable "subnet_id" {
  description = "Optional subnet ID (null uses default VPC subnet)."
  type        = string
  default     = null
  nullable    = true
}

variable "budget_alert_emails" {
  description = "Optional email subscribers for AWS Budget alerts."
  type        = list(string)
  default     = []
}
