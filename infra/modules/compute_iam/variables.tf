variable "env" {
  description = "SAMAV environment name (dev, qa, prod)."
  type        = string

  validation {
    condition     = contains(["dev", "qa", "prod"], var.env)
    error_message = "env must be one of: dev, qa, prod."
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
