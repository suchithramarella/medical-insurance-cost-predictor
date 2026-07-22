-- schema.sql
-- Run this manually (e.g. `mysql -u root -p < database/schema.sql`) if you
-- prefer setting up the database yourself instead of letting database.py
-- auto-create it on first run.

CREATE DATABASE IF NOT EXISTS insurance_prediction;
USE insurance_prediction;

CREATE TABLE IF NOT EXISTS prediction_history (
    id INT AUTO_INCREMENT PRIMARY KEY,
    name VARCHAR(100),
    age INT NOT NULL,
    gender VARCHAR(10) NOT NULL,
    bmi FLOAT NOT NULL,
    children INT NOT NULL,
    smoker VARCHAR(5) NOT NULL,
    region VARCHAR(20) NOT NULL,
    predicted_cost FLOAT NOT NULL,
    prediction_date DATETIME NOT NULL
);
