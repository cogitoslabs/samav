terraform {
  required_version = ">= 1.16.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }
}

data "aws_iam_policy_document" "spot_worker_assume_role" {
  statement {
    sid     = "AllowEC2AssumeRole"
    effect  = "Allow"
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["ec2.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "spot_worker" {
  name               = "samav-${var.env}-spot-worker"
  assume_role_policy = data.aws_iam_policy_document.spot_worker_assume_role.json
  description        = "Least-privilege IAM role for SAMAV ${var.env} ephemeral Spot GPU workers."
}

resource "aws_iam_role_policy_attachment" "ssm_core" {
  role       = aws_iam_role.spot_worker.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore"
}

data "aws_iam_policy_document" "spot_worker_least_privilege" {
  statement {
    sid    = "EnvBucketList"
    effect = "Allow"
    actions = [
      "s3:ListBucket",
      "s3:GetBucketLocation",
    ]
    resources = [var.mlops_bucket_arn]
  }

  statement {
    sid    = "EnvBucketObjectRW"
    effect = "Allow"
    actions = [
      "s3:GetObject",
      "s3:PutObject",
      "s3:AbortMultipartUpload",
    ]
    resources = ["${var.mlops_bucket_arn}/*"]
  }

  statement {
    sid    = "SharedRawBucketList"
    effect = "Allow"
    actions = [
      "s3:ListBucket",
      "s3:GetBucketLocation",
    ]
    resources = [var.shared_raw_bucket_arn]
  }

  statement {
    sid       = "SharedRawBucketReadOnly"
    effect    = "Allow"
    actions   = ["s3:GetObject"]
    resources = ["${var.shared_raw_bucket_arn}/*"]
  }

  statement {
    sid    = "EnvKmsUse"
    effect = "Allow"
    actions = [
      "kms:Decrypt",
      "kms:Encrypt",
      "kms:GenerateDataKey*",
      "kms:DescribeKey",
    ]
    resources = [var.kms_key_arn]
  }

  statement {
    sid    = "BootstrapKmsDecrypt"
    effect = "Allow"
    actions = [
      "kms:Decrypt",
      "kms:DescribeKey",
    ]
    resources = [var.bootstrap_kms_key_arn]
  }
}

resource "aws_iam_role_policy" "spot_worker_least_privilege" {
  name   = "samav-${var.env}-spot-worker-policy"
  role   = aws_iam_role.spot_worker.id
  policy = data.aws_iam_policy_document.spot_worker_least_privilege.json
}

resource "aws_iam_instance_profile" "spot_worker" {
  name = "samav-${var.env}-spot-worker"
  role = aws_iam_role.spot_worker.name
}

data "aws_iam_policy_document" "spot_worker_passrole" {
  statement {
    sid       = "PassSpotWorkerRoleToEC2"
    effect    = "Allow"
    actions   = ["iam:PassRole"]
    resources = [aws_iam_role.spot_worker.arn]

    condition {
      test     = "StringEquals"
      variable = "iam:PassedToService"
      values   = ["ec2.amazonaws.com"]
    }
  }

  statement {
    sid    = "InspectSpotWorkerRoleAndProfile"
    effect = "Allow"
    actions = [
      "iam:GetRole",
      "iam:GetInstanceProfile",
    ]
    resources = [
      aws_iam_role.spot_worker.arn,
      aws_iam_instance_profile.spot_worker.arn,
    ]
  }
}

resource "aws_iam_policy" "spot_worker_passrole" {
  name        = "samav-${var.env}-spot-worker-passrole"
  description = "Allows SkyPilot controller or developers to pass the SAMAV ${var.env} Spot worker role to EC2."
  policy      = data.aws_iam_policy_document.spot_worker_passrole.json
}
