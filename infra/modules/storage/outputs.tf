output "mlops_bucket_name" {
  description = "Environment-isolated encrypted MLOps S3 bucket name."
  value       = aws_s3_bucket.mlops.bucket
}

output "mlops_bucket_arn" {
  description = "Environment-isolated encrypted MLOps S3 bucket ARN."
  value       = aws_s3_bucket.mlops.arn
}

output "kms_key_arn" {
  description = "ARN of the environment KMS key."
  value       = aws_kms_key.env.arn
}

output "kms_key_id" {
  description = "ID of the environment KMS key."
  value       = aws_kms_key.env.key_id
}
