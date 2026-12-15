variable "env" {
  description = "Target SAMAV environment (dev, qa, prod)."
  type        = string

  validation {
    condition     = contains(["dev", "qa", "prod"], var.env)
    error_message = "env must be one of: dev, qa, prod."
  }
}

variable "account_id" {
  description = "AWS account ID owning the storage resources."
  type        = string
}

variable "aws_region" {
  description = "AWS region hosting the storage resources."
  type        = string
}

variable "enable_deletion_protection" {
  description = "When true, disables force_destroy and increases KMS deletion window."
  type        = bool
  default     = false
}
