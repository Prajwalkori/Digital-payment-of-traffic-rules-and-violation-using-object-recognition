-- Create the database if it doesn't exist
CREATE DATABASE IF NOT EXISTS helmet_detection;
USE helmet_detection;

-- Create detections table
CREATE TABLE IF NOT EXISTS detections (
    id INT AUTO_INCREMENT PRIMARY KEY,
    vehicle_type VARCHAR(50) NOT NULL,
    license_plate VARCHAR(20) NOT NULL,
    triple_riding ENUM('Yes', 'No') DEFAULT 'No',
    helmet_violation ENUM('Yes', 'No') DEFAULT 'No',
    speed FLOAT DEFAULT 0,
    fine INT DEFAULT 0,
    detection_time DATETIME NOT NULL,
    video_name VARCHAR(255) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    license_plate_image VARCHAR(255) NOT NULL,
    vehicle_image VARCHAR(255) NOT NULL
);

-- Create license_data table
CREATE TABLE IF NOT EXISTS license_data (
    id INT AUTO_INCREMENT PRIMARY KEY,
    Name VARCHAR(100) NOT NULL,
    Aadhar_number VARCHAR(12) NOT NULL,
    License_number VARCHAR(20) NOT NULL UNIQUE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_license_number (License_number)
);

-- Add foreign key constraint (optional, uncomment if needed)
-- ALTER TABLE detections
-- ADD CONSTRAINT fk_license_plate
-- FOREIGN KEY (license_plate) REFERENCES license_data(License_number)
-- ON DELETE SET NULL
-- ON UPDATE CASCADE; 