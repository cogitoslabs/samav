variable "env" {
  description = "SAMAV environment name (dev, qa, prod)."
  type        = string

  validation {
    condition     = contains(["dev", "qa", "prod"], var.env)
    error_message = "env must be one of: dev, qa, prod."
  }
}

variable "account_id" {
  description = "AWS account ID owning the environment resources."
  type        = string

  validation {
    condition     = can(regex("^[0-9]{12}$", var.account_id))
    error_message = "account_id must be a 12-digit AWS account ID."
  }
}

variable "aws_region" {
  description = "AWS region of this environment."
  type        = string

  validation {
    condition     = can(regex("^[a-z]{2}-[a-z]+-[0-9]$", var.aws_region))
    error_message = "aws_region must match format like us-east-1."
  }
}

variable "mlops_bucket_arn" {
  description = "ARN of the environment-isolated MLOps S3 bucket."
  type        = string
}

variable "kms_key_arn" {
  description = "ARN of the environment KMS key protecting the MLOps S3 bucket."
  type        = string
}

variable "shared_raw_bucket_arn" {
  description = "ARN of the shared read-only raw datasets S3 bucket."
  type        = string
}

variable "bootstrap_kms_key_arn" {
  description = "ARN of the bootstrap KMS key protecting the shared raw datasets bucket."
  type        = string
}
