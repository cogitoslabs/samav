output "aws_region" {
  description = "AWS region hosting the bootstrap state and shared raw buckets."
  value       = var.aws_region
}

output "tfstate_bucket_name" {
  description = "S3 bucket name for remote Terraform state."
  value       = aws_s3_bucket.tfstate.bucket
}

output "shared_raw_bucket_name" {
  description = "Shared read-only S3 bucket name for public datasets."
  value       = aws_s3_bucket.raw_shared.bucket
}

output "shared_raw_bucket_arn" {
  description = "ARN of the shared read-only S3 bucket for public datasets."
  value       = aws_s3_bucket.raw_shared.arn
}

output "bootstrap_kms_key_arn" {
  description = "KMS key ARN encrypting Terraform state and shared raw datasets."
  value       = aws_kms_key.bootstrap.arn
}
