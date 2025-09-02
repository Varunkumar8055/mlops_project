#use  Python
FROM python:3.10-slim

# Set the working directory in the container
WORKDIR /app

# Copy the requirements file into the container
COPY requirements.txt .
COPY app/ ./app/
COPY diabetes.csv .
COPY train.py .

# Install the dependencis
RUN pip install --no-cache-dir -r requirements.txt

# Train the model
RUN python train.py

# Expose the port the app runs on
EXPOSE 8000

# Run the flask application
CMD [ "python","app/app.py"]