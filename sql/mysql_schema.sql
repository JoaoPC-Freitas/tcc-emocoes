SET NAMES utf8mb4 COLLATE utf8mb4_0900_ai_ci;
CREATE TABLE IF NOT EXISTS documents (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  source VARCHAR(40) NOT NULL,
  external_id VARCHAR(40),
  text LONGTEXT NOT NULL,
  lang VARCHAR(10),
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  INDEX idx_source (source)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;
CREATE TABLE IF NOT EXISTS labels (
  id TINYINT PRIMARY KEY,
  name VARCHAR(20) NOT NULL UNIQUE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;
INSERT IGNORE INTO labels (id,name) VALUES
 (1,'alegria'),(2,'tristeza'),(3,'raiva'),
 (4,'medo'),(5,'nojo'),(6,'surpresa'),(7,'desprezo');
CREATE TABLE IF NOT EXISTS annotations (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  document_id BIGINT NOT NULL,
  label_id TINYINT NOT NULL,
  annotator VARCHAR(64),
  confidence DECIMAL(5,4),
  split ENUM('train','val','test'),
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE,
  FOREIGN KEY (label_id) REFERENCES labels(id),
  INDEX idx_ann_doc (document_id),
  INDEX idx_ann_split (split)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;
CREATE TABLE IF NOT EXISTS predictions (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  model_version VARCHAR(50) NOT NULL,
  document_id BIGINT NOT NULL,
  label_id TINYINT NOT NULL,
  prob DECIMAL(5,4) NOT NULL,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE,
  FOREIGN KEY (label_id) REFERENCES labels(id),
  UNIQUE KEY uq_pred_top1 (model_version, document_id),
  INDEX idx_pred_model (model_version)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;
CREATE TABLE IF NOT EXISTS feedback (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  document_id BIGINT NOT NULL,
  user_label TINYINT,
  notes VARCHAR(255),
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE,
  INDEX idx_fb_doc (document_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;
