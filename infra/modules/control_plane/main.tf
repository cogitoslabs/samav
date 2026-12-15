terraform {
  required_version = ">= 1.16.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }
}

data "aws_vpc" "default" {
  count   = var.vpc_id == null ? 1 : 0
  default = true
}

data "aws_ssm_parameter" "al2023_arm64" {
  name = "/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-arm64"
}

locals {
  effective_vpc_id = var.vpc_id != null ? var.vpc_id : data.aws_vpc.default[0].id
}

data "aws_iam_policy_document" "ec2_assume_role" {
  statement {
    effect  = "Allow"
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["ec2.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "control_plane" {
  name               = "samav-${var.env}-control-plane-role"
  assume_role_policy = data.aws_iam_policy_document.ec2_assume_role.json

  tags = {
    Name        = "samav-${var.env}-control-plane-role"
    Project     = "samav"
    Environment = var.env
    ManagedBy   = "terraform"
  }
}

resource "aws_iam_role_policy_attachment" "ssm_core" {
  role       = aws_iam_role.control_plane.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore"
}

data "aws_iam_policy_document" "control_plane_least_privilege" {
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
      "s3:DeleteObject",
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

  statement {
    sid    = "SsmMlflowParameters"
    effect = "Allow"
    actions = [
      "ssm:GetParameter",
      "ssm:GetParameters",
    ]
    resources = [
      "arn:aws:ssm:${var.aws_region}:${var.account_id}:parameter/samav/${var.env}/mlflow/*",
    ]
  }
}

resource "aws_iam_role_policy" "control_plane_least_privilege" {
  name   = "samav-${var.env}-control-plane-policy"
  role   = aws_iam_role.control_plane.id
  policy = data.aws_iam_policy_document.control_plane_least_privilege.json
}

resource "aws_iam_instance_profile" "control_plane" {
  name = "samav-${var.env}-control-plane-profile"
  role = aws_iam_role.control_plane.name

  tags = {
    Name        = "samav-${var.env}-control-plane-profile"
    Project     = "samav"
    Environment = var.env
    ManagedBy   = "terraform"
  }
}

resource "aws_security_group" "control_plane" {
  name        = "samav-${var.env}-control-plane-sg"
  description = "Zero-ingress security group for SAMAV ${var.env} MLflow control plane (SSM access only)"
  vpc_id      = local.effective_vpc_id

  tags = {
    Name        = "samav-${var.env}-control-plane-sg"
    Project     = "samav"
    Environment = var.env
    ManagedBy   = "terraform"
  }
}

resource "aws_vpc_security_group_egress_rule" "https_443" {
  security_group_id = aws_security_group.control_plane.id
  description       = "Outbound HTTPS for AWS SSM, S3, KMS, dnf, and container registries"
  ip_protocol       = "tcp"
  from_port         = 443
  to_port           = 443
  cidr_ipv4         = "0.0.0.0/0"

  tags = {
    Name = "samav-${var.env}-egress-https"
  }
}

resource "aws_vpc_security_group_egress_rule" "dns_udp" {
  security_group_id = aws_security_group.control_plane.id
  description       = "Outbound DNS UDP 53"
  ip_protocol       = "udp"
  from_port         = 53
  to_port           = 53
  cidr_ipv4         = "0.0.0.0/0"

  tags = {
    Name = "samav-${var.env}-egress-dns-udp"
  }
}

resource "aws_vpc_security_group_egress_rule" "dns_tcp" {
  security_group_id = aws_security_group.control_plane.id
  description       = "Outbound DNS TCP 53"
  ip_protocol       = "tcp"
  from_port         = 53
  to_port           = 53
  cidr_ipv4         = "0.0.0.0/0"

  tags = {
    Name = "samav-${var.env}-egress-dns-tcp"
  }
}

resource "aws_vpc_security_group_egress_rule" "ntp_time_sync" {
  security_group_id = aws_security_group.control_plane.id
  description       = "Amazon Time Sync Service NTP UDP 123"
  ip_protocol       = "udp"
  from_port         = 123
  to_port           = 123
  cidr_ipv4         = "169.254.169.123/32"

  tags = {
    Name = "samav-${var.env}-egress-ntp"
  }
}

resource "aws_instance" "control_plane" {
  ami                     = data.aws_ssm_parameter.al2023_arm64.value
  instance_type           = var.instance_type
  subnet_id               = var.subnet_id
  vpc_security_group_ids  = [aws_security_group.control_plane.id]
  iam_instance_profile    = aws_iam_instance_profile.control_plane.name
  disable_api_termination = var.enable_deletion_protection

  metadata_options {
    http_endpoint               = "enabled"
    http_tokens                 = "required"
    http_put_response_hop_limit = 2
  }

  root_block_device {
    volume_type           = "gp3"
    volume_size           = var.ebs_volume_size_gb
    encrypted             = true
    kms_key_id            = var.kms_key_arn
    delete_on_termination = !var.enable_deletion_protection
  }

  user_data = <<-EOF
    #!/usr/bin/env bash
    set -euo pipefail
    dnf install -y docker
    systemctl enable --now docker
    mkdir -p /usr/local/lib/docker/cli-plugins /opt/samav/control-plane
    if [ ! -x /usr/local/lib/docker/cli-plugins/docker-compose ]; then
      ARCH="$(uname -m)"
      if [ "$ARCH" = "aarch64" ]; then
        COMPOSE_ARCH="aarch64"
      else
        COMPOSE_ARCH="x86_64"
      fi
      curl -fsSL "https://github.com/docker/compose/releases/latest/download/docker-compose-linux-$${COMPOSE_ARCH}" \
        -o /usr/local/lib/docker/cli-plugins/docker-compose
      chmod 0755 /usr/local/lib/docker/cli-plugins/docker-compose
    fi
    BUILDX_VER="v0.39.1"
    if [ ! -x /usr/local/lib/docker/cli-plugins/docker-buildx ] || ! /usr/local/lib/docker/cli-plugins/docker-buildx version 2>/dev/null | grep -q "$${BUILDX_VER}"; then
      ARCH="$(uname -m)"
      if [ "$ARCH" = "aarch64" ]; then
        BUILDX_ARCH="arm64"
      else
        BUILDX_ARCH="amd64"
      fi
      curl -fsSL "https://github.com/docker/buildx/releases/download/$${BUILDX_VER}/buildx-$${BUILDX_VER}.linux-$${BUILDX_ARCH}" \
        -o /usr/local/lib/docker/cli-plugins/docker-buildx
      chmod 0755 /usr/local/lib/docker/cli-plugins/docker-buildx
    fi
  EOF

  tags = {
    Name        = "samav-${var.env}-control-plane"
    Project     = "samav"
    Environment = var.env
    ManagedBy   = "terraform"
  }
}

resource "aws_sns_topic" "budget_alerts" {
  name              = "samav-${var.env}-budget-alerts"
  kms_master_key_id = var.kms_key_arn

  tags = {
    Name        = "samav-${var.env}-budget-alerts"
    Project     = "samav"
    Environment = var.env
    ManagedBy   = "terraform"
  }
}

data "aws_iam_policy_document" "budget_alerts_sns_policy" {
  statement {
    sid       = "AllowAwsBudgetsPublish"
    effect    = "Allow"
    actions   = ["sns:Publish"]
    resources = [aws_sns_topic.budget_alerts.arn]

    principals {
      type        = "Service"
      identifiers = ["budgets.amazonaws.com"]
    }

    condition {
      test     = "StringEquals"
      variable = "aws:SourceAccount"
      values   = [var.account_id]
    }
  }
}

resource "aws_sns_topic_policy" "budget_alerts" {
  arn    = aws_sns_topic.budget_alerts.arn
  policy = data.aws_iam_policy_document.budget_alerts_sns_policy.json
}

resource "aws_sns_topic_subscription" "budget_emails" {
  for_each = toset(var.budget_alert_emails)

  topic_arn = aws_sns_topic.budget_alerts.arn
  protocol  = "email"
  endpoint  = each.value
}

resource "aws_budgets_budget" "monthly" {
  name         = "samav-${var.env}-monthly-budget"
  budget_type  = "COST"
  limit_amount = var.monthly_budget_limit_usd
  limit_unit   = "USD"
  time_unit    = "MONTHLY"

  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 80
    threshold_type             = "PERCENTAGE"
    notification_type          = "ACTUAL"
    subscriber_sns_topic_arns  = [aws_sns_topic.budget_alerts.arn]
    subscriber_email_addresses = var.budget_alert_emails
  }

  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 100
    threshold_type             = "PERCENTAGE"
    notification_type          = "FORECASTED"
    subscriber_sns_topic_arns  = [aws_sns_topic.budget_alerts.arn]
    subscriber_email_addresses = var.budget_alert_emails
  }
}
