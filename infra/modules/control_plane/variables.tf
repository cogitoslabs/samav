variable "env" {
  description = "Target SAMAV environment (dev, qa, prod)."
  type        = string

  validation {
    condition     = contains(["dev", "qa", "prod"], var.env)
    error_message = "env must be one of: dev, qa, prod."
  }
}

variable "account_id" {
  description = "AWS account ID owning the control plane."
  type        = string
}

variable "aws_region" {
  description = "AWS region hosting the control plane."
  type        = string
}

variable "mlops_bucket_arn" {
  description = "ARN of the environment-isolated MLOps S3 bucket."
  type        = string
}

variable "mlops_bucket_name" {
  description = "Name of the environment-isolated MLOps S3 bucket."
  type        = string
}

variable "kms_key_arn" {
  description = "ARN of the environment KMS key."
  type        = string
}

variable "shared_raw_bucket_arn" {
  description = "ARN of the shared read-only raw dataset bucket."
  type        = string
}

variable "bootstrap_kms_key_arn" {
  description = "ARN of the bootstrap KMS key encrypting the shared raw dataset bucket."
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
  default     = 30
}

variable "monthly_budget_limit_usd" {
  description = "Monthly AWS Budgets cost threshold in USD."
  type        = string
  default     = "25"
}

variable "enable_deletion_protection" {
  description = "Enable EC2 termination protection and retain EBS volume on termination."
  type        = bool
  default     = false
}

variable "vpc_id" {
  description = "Optional VPC ID; defaults to the account default VPC when null."
  type        = string
  default     = null
  nullable    = true
}

variable "subnet_id" {
  description = "Optional subnet ID; lets AWS choose a default VPC subnet when null."
  type        = string
  default     = null
  nullable    = true
}

variable "budget_alert_emails" {
  description = "Optional list of email addresses subscribed to AWS Budget notifications."
  type        = list(string)
  default     = []
}
