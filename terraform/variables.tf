variable "region" {
  description = "AWS region to deploy to"
  type        = string
  default     = "eu-central-1"
}

variable "instance_type" {
  description = "t3.large = 2 vCPU / 8 GB: Docling, the reranker and the Ollama embedding model (installed on the host) share one machine. 4 GB is too tight."
  type        = string
  default     = "t3.large"
}

variable "root_volume_gb" {
  description = "System disk: the OS and the Docker images (the app image is several GB)"
  type        = number
  default     = 30
}

variable "data_volume_gb" {
  description = "Separate disk for everything that must survive: vector store, databases, PDFs, model caches, certificates"
  type        = number
  default     = 50
}

variable "domain" {
  description = "Host name that points at the server's address, for HTTPS. Empty = use <ip>.nip.io, which gets a certificate with no DNS setup (shared service: fine to try, use your own name for anything lasting)."
  type        = string
  default     = ""
}

variable "signup_closed" {
  description = "true = nobody can create an account over the web (create them with `python -m backend.create_user`). Keep true on a public address: every question spends DeepSeek credits."
  type        = bool
  default     = true
}

variable "vector_backend" {
  description = "chroma (the default) or qdrant. Switch to qdrant only after the existing data is copied with `python -m backend.migrate_to_qdrant`, or users lose sight of their documents."
  type        = string
  default     = "chroma"
  validation {
    condition     = contains(["chroma", "qdrant"], var.vector_backend)
    error_message = "vector_backend must be chroma or qdrant."
  }
}

variable "budget_email" {
  description = "Who is emailed when spending reaches 80% of the monthly budget, or is forecast to exceed it"
  type        = string
}

variable "monthly_budget_usd" {
  description = "Monthly budget used for the alert (it only warns, it does not stop anything)"
  type        = number
  default     = 100
}
