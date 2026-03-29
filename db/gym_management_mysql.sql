-- =========================================================
-- Gym Management System (MySQL 8+)
-- Execution order: Tables -> Views/Functions/Triggers -> Seed Data -> Demo Query
-- =========================================================

-- Create/use a database (recommended)
CREATE DATABASE IF NOT EXISTS gym_management;
USE gym_management;

-- Clean re-run (drop in dependency-safe order)
DROP VIEW IF EXISTS Trainer_Workload;
DROP TRIGGER IF EXISTS trg_member_audit_insert;
DROP FUNCTION IF EXISTS Calculate_Tax;

DROP TABLE IF EXISTS Activity_Log;
DROP TABLE IF EXISTS Payment;
DROP TABLE IF EXISTS Member;
DROP TABLE IF EXISTS Equipment;
DROP TABLE IF EXISTS Trainer;
DROP TABLE IF EXISTS Branch;

-- =========================================================
-- 1) TABLES
-- =========================================================

CREATE TABLE Branch (
  branch_id       INT AUTO_INCREMENT PRIMARY KEY,
  branch_name     VARCHAR(100) NOT NULL,
  location        VARCHAR(150) NOT NULL,
  contact_number  VARCHAR(20)  NOT NULL,
  UNIQUE KEY uq_branch_contact (contact_number)
) ENGINE=InnoDB;

CREATE TABLE Trainer (
  trainer_id      INT AUTO_INCREMENT PRIMARY KEY,
  name            VARCHAR(100) NOT NULL,
  specialization  ENUM('Strength', 'Cardio', 'Yoga', 'CrossFit', 'Physio') NOT NULL,
  salary          DECIMAL(10,2) NOT NULL,
  branch_id       INT NOT NULL,
  CONSTRAINT fk_trainer_branch
    FOREIGN KEY (branch_id) REFERENCES Branch(branch_id)
    ON DELETE RESTRICT
    ON UPDATE CASCADE
) ENGINE=InnoDB;

CREATE TABLE Member (
  member_id    INT AUTO_INCREMENT PRIMARY KEY,
  name         VARCHAR(100) NOT NULL,
  email        VARCHAR(150) NOT NULL,
  phone        VARCHAR(20)  NOT NULL,
  join_date    DATE NOT NULL,
  status       ENUM('Active', 'Expired') NOT NULL,
  trainer_id   INT NULL,
  UNIQUE KEY uq_member_email (email),
  UNIQUE KEY uq_member_phone (phone),
  CONSTRAINT fk_member_trainer
    FOREIGN KEY (trainer_id) REFERENCES Trainer(trainer_id)
    ON DELETE SET NULL
    ON UPDATE CASCADE
) ENGINE=InnoDB;

CREATE TABLE Payment (
  payment_id      INT AUTO_INCREMENT PRIMARY KEY,
  member_id       INT NOT NULL,
  amount          DECIMAL(10,2) NOT NULL,
  payment_date    DATE NOT NULL,
  payment_method  ENUM('Cash', 'Card', 'UPI', 'BankTransfer') NOT NULL,
  CONSTRAINT fk_payment_member
    FOREIGN KEY (member_id) REFERENCES Member(member_id)
    ON DELETE CASCADE
    ON UPDATE CASCADE
) ENGINE=InnoDB;

CREATE TABLE Equipment (
  equip_id    INT AUTO_INCREMENT PRIMARY KEY,
  name        VARCHAR(120) NOT NULL,
  type        VARCHAR(80)  NOT NULL,
  status      ENUM('Working', 'Maintenance') NOT NULL,
  branch_id   INT NOT NULL,
  CONSTRAINT fk_equipment_branch
    FOREIGN KEY (branch_id) REFERENCES Branch(branch_id)
    ON DELETE RESTRICT
    ON UPDATE CASCADE
) ENGINE=InnoDB;

-- Activity log for auditing inserts into Member
CREATE TABLE Activity_Log (
  log_id      BIGINT AUTO_INCREMENT PRIMARY KEY,
  log_time    TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  message     VARCHAR(255) NOT NULL
) ENGINE=InnoDB;

-- =========================================================
-- 2) VIEWS / FUNCTIONS / TRIGGERS
-- =========================================================

-- View: total members assigned per trainer
CREATE VIEW Trainer_Workload AS
SELECT
  t.trainer_id,
  t.name AS trainer_name,
  t.specialization,
  t.branch_id,
  COUNT(m.member_id) AS total_members
FROM Trainer t
LEFT JOIN Member m
  ON m.trainer_id = t.trainer_id
GROUP BY
  t.trainer_id, t.name, t.specialization, t.branch_id;

DELIMITER $$

-- Function: Calculate_Tax (12% tax added)
CREATE FUNCTION Calculate_Tax(base_amount DECIMAL(10,2))
RETURNS DECIMAL(10,2)
DETERMINISTIC
BEGIN
  RETURN ROUND(base_amount * 1.12, 2);
END$$

-- Trigger: Audit log on new member insertion
CREATE TRIGGER trg_member_audit_insert
AFTER INSERT ON Member
FOR EACH ROW
BEGIN
  INSERT INTO Activity_Log(message)
  VALUES (
    CONCAT(
      'New member inserted: member_id=', NEW.member_id,
      ', name=', NEW.name,
      ', email=', NEW.email
    )
  );
END$$

DELIMITER ;

-- =========================================================
-- 3) SEED DATA
-- =========================================================

-- Branches (>=2)
INSERT INTO Branch (branch_name, location, contact_number) VALUES
('Downtown Fitness Hub', 'MG Road, Bengaluru', '080-40001234'),
('Lakeside Strength Center', 'Powai, Mumbai', '022-50005678');

-- Trainers (>=3)
INSERT INTO Trainer (name, specialization, salary, branch_id) VALUES
('Aarav Mehta', 'Strength', 45000.00, 1),
('Neha Sharma', 'Yoga',     40000.00, 1),
('Kabir Khan',  'Cardio',   42000.00, 2);

-- Members (>=5) with unique email + phone
INSERT INTO Member (name, email, phone, join_date, status, trainer_id) VALUES
('Riya Patel',   'riya.patel@example.com',   '9000000001', '2026-01-10', 'Active',  1),
('Arjun Verma',  'arjun.verma@example.com',  '9000000002', '2026-01-12', 'Active',  1),
('Simran Kaur',  'simran.kaur@example.com',  '9000000003', '2026-02-01', 'Active',  2),
('Dev Malhotra', 'dev.malhotra@example.com', '9000000004', '2026-02-15', 'Expired', 3),
('Ananya Iyer',  'ananya.iyer@example.com',  '9000000005', '2026-03-01', 'Active',  3);

-- Payments (>=5)
INSERT INTO Payment (member_id, amount, payment_date, payment_method) VALUES
(1, 1500.00, '2026-01-10', 'UPI'),
(2, 1500.00, '2026-01-12', 'Card'),
(3, 2000.00, '2026-02-01', 'Cash'),
(4, 1500.00, '2026-02-15', 'BankTransfer'),
(5, 2000.00, '2026-03-01', 'UPI');

-- Optional equipment seed (uncomment if you want demo rows)
-- INSERT INTO Equipment (name, type, status, branch_id) VALUES
-- ('Treadmill X1', 'Cardio', 'Working', 1),
-- ('Bench Press Pro', 'Strength', 'Maintenance', 2);

-- =========================================================
-- 4) DEMO QUERIES
-- =========================================================

-- Complex join query (Member + Trainer + Branch location)
SELECT
  m.name AS member_name,
  t.name AS trainer_name,
  b.location AS branch_location
FROM Member m
LEFT JOIN Trainer t
  ON m.trainer_id = t.trainer_id
LEFT JOIN Branch b
  ON t.branch_id = b.branch_id
ORDER BY m.member_id;

-- Workload view
SELECT * FROM Trainer_Workload ORDER BY trainer_id;

-- Check audit logs from the trigger
SELECT * FROM Activity_Log ORDER BY log_id;

-- Tax function example
SELECT 1000.00 AS base_amount, Calculate_Tax(1000.00) AS total_with_tax;

