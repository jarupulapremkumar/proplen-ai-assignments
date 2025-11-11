# ------------------------------------------------------------
# Dockerfile for Django (using uv instead of pip)
# ------------------------------------------------------------
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies (for Django + PDF parsing)
RUN apt-get update && apt-get install -y \
    curl \
    tesseract-ocr \
    libgl1-mesa-glx \
    ghostscript \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/*

# Install uv (faster package manager)
RUN curl -LsSf https://astral.sh/uv/install.sh | sh

# Copy project files
COPY . .

# Use uv to install dependencies
RUN uv sync --frozen

# Expose Django port
EXPOSE 8001

# Run migrations + start server
CMD ["sh", "-c", "python manage.py migrate && python manage.py runserver 0.0.0.0:8001"]
