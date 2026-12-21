terraform {
  required_version = ">= 1.16.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }

  backend "s3" {
    key          = "envs/prod/terraform.tfstate"
    encrypt      = true
    use_lockfile = true
  }
}

provider "aws" {
  region = var.aws_region

  default_tags {
    tags = {
      Project     = "samav"
      Environment = var.env
      ManagedBy   = "terraform"
    }
  }
}

data "aws_caller_identity" "current" {}

module "storage" {
  source = "../../modules/storage"

  env                        = var.env
  account_id                 = data.aws_caller_identity.current.account_id
  aws_region                 = var.aws_region
  enable_deletion_protection = var.enable_deletion_protection
}

module "control_plane" {
  source = "../../modules/control_plane"

  env                        = var.env
  account_id                 = data.aws_caller_identity.current.account_id
  aws_region                 = var.aws_region
  mlops_bucket_arn           = module.storage.mlops_bucket_arn
  mlops_bucket_name          = module.storage.mlops_bucket_name
  kms_key_arn                = module.storage.kms_key_arn
  shared_raw_bucket_arn      = var.shared_raw_bucket_arn
  bootstrap_kms_key_arn      = var.bootstrap_kms_key_arn
  instance_type              = var.instance_type
  ebs_volume_size_gb         = var.ebs_volume_size_gb
  monthly_budget_limit_usd   = var.monthly_budget_limit_usd
  enable_deletion_protection = var.enable_deletion_protection
  vpc_id                     = var.vpc_id
  subnet_id                  = var.subnet_id
  budget_alert_emails        = var.budget_alert_emails
}

module "compute_iam" {
  source = "../../modules/compute_iam"

  env                   = var.env
  account_id            = data.aws_caller_identity.current.account_id
  aws_region            = var.aws_region
  mlops_bucket_arn      = module.storage.mlops_bucket_arn
  kms_key_arn           = module.storage.kms_key_arn
  shared_raw_bucket_arn = var.shared_raw_bucket_arn
  bootstrap_kms_key_arn = var.bootstrap_kms_key_arn
}
