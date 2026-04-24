"""
GDPR Compliance Utilities

Implements data minimization, accuracy, and rectification utilities
for regulatory compliance in privacy-preserving LLM systems.
"""

import json
from typing import Dict, List, Optional, Set, Tuple, Any, Union
from dataclasses import dataclass, asdict
from enum import Enum
from datetime import datetime, timedelta
import logging
from pathlib import Path
import hashlib
import sqlite3
from collections import defaultdict
import pandas as pd

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GDPRPrinciple(Enum):
    """GDPR principles for data processing."""
    LAWFULNESS = "lawfulness"
    FAIRNESS = "fairness"
    TRANSPARENCY = "transparency"
    PURPOSE_LIMITATION = "purpose_limitation"
    DATA_MINIMIZATION = "data_minimization"
    ACCURACY = "accuracy"
    STORAGE_LIMITATION = "storage_limitation"
    INTEGRITY_CONFIDENTIALITY = "integrity_confidentiality"
    ACCOUNTABILITY = "accountability"


class ConsentStatus(Enum):
    """Consent status for data processing."""
    GIVEN = "given"
    WITHDRAWN = "withdrawn"
    PENDING = "pending"
    EXPIRED = "expired"
    NOT_REQUIRED = "not_required"


class DataSubjectRight(Enum):
    """Data subject rights under GDPR."""
    ACCESS = "access"
    RECTIFICATION = "rectification"
    ERASURE = "erasure"
    RESTRICT_PROCESSING = "restrict_processing"
    DATA_PORTABILITY = "data_portability"
    OBJECT = "object"
    AUTOMATED_DECISION_MAKING = "automated_decision_making"


@dataclass
class ConsentRecord:
    """Record of data subject consent."""
    subject_id: str
    purpose: str
    consent_status: ConsentStatus
    timestamp: str
    expiry_date: Optional[str]
    legal_basis: str
    processing_details: Dict[str, Any]
    withdrawal_method: Optional[str] = None


@dataclass
class DataProcessingRecord:
    """Record of data processing activities."""
    processing_id: str
    subject_id: str
    data_types: List[str]
    purpose: str
    legal_basis: str
    timestamp: str
    retention_period: str
    processor_details: Dict[str, Any]
    security_measures: List[str]


@dataclass
class RectificationRequest:
    """Data rectification request."""
    request_id: str
    subject_id: str
    incorrect_data: Dict[str, Any]
    corrected_data: Dict[str, Any]
    reason: str
    timestamp: str
    status: str
    processed_by: Optional[str] = None
    completion_date: Optional[str] = None


class GDPRComplianceManager:
    """
    Manages GDPR compliance including consent management, 
    data minimization, and subject rights handling.
    """
    
    def __init__(self, db_path: str = "gdpr_compliance.db"):
        self.db_path = db_path
        self._init_database()
        
        # Retention policies by data type and purpose
        self.retention_policies = {
            "personal_identifiers": {"analytics": 365, "support": 1095, "research": 2555},
            "behavioral_data": {"analytics": 730, "support": 365, "research": 1825},
            "sensitive_data": {"healthcare": 3650, "financial": 2555, "research": 1825},
            "communication_logs": {"support": 1095, "audit": 2555, "compliance": 3650}
        }
        
        # Legal bases for processing
        self.legal_bases = {
            "consent": "Article 6(1)(a) - Consent of the data subject",
            "contract": "Article 6(1)(b) - Performance of a contract",
            "legal_obligation": "Article 6(1)(c) - Compliance with legal obligation",
            "vital_interests": "Article 6(1)(d) - Protection of vital interests",
            "public_task": "Article 6(1)(e) - Performance of public task",
            "legitimate_interests": "Article 6(1)(f) - Legitimate interests"
        }
    
    def _init_database(self):
        """Initialize SQLite database for GDPR compliance tracking."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Consent management table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS consent_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                subject_id TEXT NOT NULL,
                purpose TEXT NOT NULL,
                consent_status TEXT NOT NULL,
                timestamp DATETIME NOT NULL,
                expiry_date DATETIME,
                legal_basis TEXT NOT NULL,
                processing_details TEXT,
                withdrawal_method TEXT,
                UNIQUE(subject_id, purpose)
            )
        """)
        
        # Data processing activities table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS processing_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                processing_id TEXT UNIQUE NOT NULL,
                subject_id TEXT NOT NULL,
                data_types TEXT NOT NULL,
                purpose TEXT NOT NULL,
                legal_basis TEXT NOT NULL,
                timestamp DATETIME NOT NULL,
                retention_period TEXT NOT NULL,
                processor_details TEXT,
                security_measures TEXT
            )
        """)
        
        # Rectification requests table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS rectification_requests (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                request_id TEXT UNIQUE NOT NULL,
                subject_id TEXT NOT NULL,
                incorrect_data TEXT,
                corrected_data TEXT,
                reason TEXT,
                timestamp DATETIME NOT NULL,
                status TEXT NOT NULL,
                processed_by TEXT,
                completion_date DATETIME
            )
        """)
        
        # Data retention tracking table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS retention_tracking (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                data_id TEXT NOT NULL,
                subject_id TEXT NOT NULL,
                data_type TEXT NOT NULL,
                purpose TEXT NOT NULL,
                creation_date DATETIME NOT NULL,
                retention_period INTEGER NOT NULL,
                deletion_due_date DATETIME NOT NULL,
                status TEXT DEFAULT 'active'
            )
        """)
        
        conn.commit()
        conn.close()
    
    def record_consent(self, subject_id: str, purpose: str, consent_given: bool,
                      legal_basis: str = "consent", processing_details: Optional[Dict] = None,
                      retention_days: Optional[int] = None) -> str:
        """
        Record data subject consent for processing.
        
        Args:
            subject_id: Unique identifier for data subject
            purpose: Purpose of data processing
            consent_given: Whether consent was given
            legal_basis: Legal basis for processing
            processing_details: Details about processing activities
            retention_days: Data retention period in days
            
        Returns:
            Consent record ID
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            consent_status = ConsentStatus.GIVEN if consent_given else ConsentStatus.WITHDRAWN
            timestamp = datetime.now().isoformat()
            
            # Calculate expiry date (default 2 years for consent)
            expiry_days = retention_days or 730
            expiry_date = (datetime.now() + timedelta(days=expiry_days)).isoformat()
            
            processing_details_json = json.dumps(processing_details or {})
            
            cursor.execute("""
                INSERT OR REPLACE INTO consent_records 
                (subject_id, purpose, consent_status, timestamp, expiry_date, 
                 legal_basis, processing_details)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (subject_id, purpose, consent_status.value, timestamp, 
                 expiry_date, legal_basis, processing_details_json))
            
            record_id = cursor.lastrowid
            conn.commit()
            conn.close()
            
            logger.info(f"Recorded consent for subject {subject_id}, purpose {purpose}")
            return str(record_id)
            
        except Exception as e:
            logger.error(f"Error recording consent: {e}")
            raise
    
    def check_consent_status(self, subject_id: str, purpose: str) -> Tuple[ConsentStatus, Optional[str]]:
        """
        Check current consent status for a data subject and purpose.
        
        Returns:
            Tuple of (consent_status, expiry_date)
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT consent_status, expiry_date FROM consent_records 
                WHERE subject_id = ? AND purpose = ?
                ORDER BY timestamp DESC LIMIT 1
            """, (subject_id, purpose))
            
            result = cursor.fetchone()
            conn.close()
            
            if result:
                status = ConsentStatus(result[0])
                expiry_date = result[1]
                
                # Check if consent has expired
                if expiry_date and datetime.fromisoformat(expiry_date) < datetime.now():
                    return ConsentStatus.EXPIRED, expiry_date
                
                return status, expiry_date
            else:
                return ConsentStatus.PENDING, None
                
        except Exception as e:
            logger.error(f"Error checking consent status: {e}")
            return ConsentStatus.PENDING, None
    
    def withdraw_consent(self, subject_id: str, purpose: str, withdrawal_method: str = "explicit_request") -> bool:
        """Withdraw consent for data processing."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            timestamp = datetime.now().isoformat()
            
            cursor.execute("""
                UPDATE consent_records 
                SET consent_status = ?, withdrawal_method = ?, timestamp = ?
                WHERE subject_id = ? AND purpose = ?
            """, (ConsentStatus.WITHDRAWN.value, withdrawal_method, timestamp, subject_id, purpose))
            
            success = cursor.rowcount > 0
            conn.commit()
            conn.close()
            
            if success:
                logger.info(f"Consent withdrawn for subject {subject_id}, purpose {purpose}")
                # Trigger data processing restrictions
                self._restrict_processing(subject_id, purpose)
            
            return success
            
        except Exception as e:
            logger.error(f"Error withdrawing consent: {e}")
            return False
    
    def minimize_data(self, data: Dict[str, Any], purpose: str, 
                     subject_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Apply data minimization principle - keep only necessary data for purpose.
        
        Args:
            data: Original data dictionary
            purpose: Processing purpose
            subject_id: Data subject identifier (for consent checking)
            
        Returns:
            Minimized data dictionary
        """
        # Define necessary fields for each purpose
        purpose_fields = {
            "analytics": ["timestamp", "session_id", "event_type", "aggregated_metrics"],
            "support": ["ticket_id", "issue_category", "resolution_status", "contact_method"],
            "research": ["anonymized_id", "demographic_group", "behavioral_patterns"],
            "compliance": ["audit_trail", "legal_basis", "processing_purpose", "retention_period"],
            "personalization": ["user_preferences", "interaction_history", "content_categories"]
        }
        
        necessary_fields = purpose_fields.get(purpose, [])
        
        # Check consent if subject_id provided
        if subject_id:
            consent_status, _ = self.check_consent_status(subject_id, purpose)
            if consent_status not in [ConsentStatus.GIVEN, ConsentStatus.NOT_REQUIRED]:
                logger.warning(f"No valid consent for subject {subject_id}, purpose {purpose}")
                return {}
        
        # Apply minimization
        minimized_data = {}
        for field in necessary_fields:
            if field in data:
                minimized_data[field] = data[field]
            else:
                # Look for similar fields (fuzzy matching)
                for data_field in data.keys():
                    if field.lower() in data_field.lower() or data_field.lower() in field.lower():
                        minimized_data[field] = data[data_field]
                        break
        
        # Add metadata about minimization
        minimized_data["_gdpr_metadata"] = {
            "original_fields": len(data),
            "minimized_fields": len(minimized_data) - 1,  # Exclude metadata
            "purpose": purpose,
            "minimization_timestamp": datetime.now().isoformat(),
            "legal_basis": "data_minimization_principle"
        }
        
        return minimized_data
    
    def handle_rectification_request(self, subject_id: str, incorrect_data: Dict[str, Any],
                                   corrected_data: Dict[str, Any], reason: str) -> str:
        """
        Handle data rectification request under Article 16.
        
        Args:
            subject_id: Data subject identifier
            incorrect_data: Data that needs correction
            corrected_data: Corrected data values
            reason: Reason for rectification
            
        Returns:
            Request ID for tracking
        """
        try:
            request_id = hashlib.sha256(
                f"{subject_id}{datetime.now().isoformat()}".encode()
            ).hexdigest()[:16]
            
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute("""
                INSERT INTO rectification_requests 
                (request_id, subject_id, incorrect_data, corrected_data, 
                 reason, timestamp, status)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (request_id, subject_id, json.dumps(incorrect_data),
                 json.dumps(corrected_data), reason, 
                 datetime.now().isoformat(), "pending"))
            
            conn.commit()
            conn.close()
            
            logger.info(f"Rectification request created: {request_id}")
            return request_id
            
        except Exception as e:
            logger.error(f"Error handling rectification request: {e}")
            raise
    
    def process_rectification_request(self, request_id: str, processed_by: str) -> bool:
        """Process and complete a rectification request."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Update request status
            cursor.execute("""
                UPDATE rectification_requests 
                SET status = ?, processed_by = ?, completion_date = ?
                WHERE request_id = ?
            """, ("completed", processed_by, datetime.now().isoformat(), request_id))
            
            success = cursor.rowcount > 0
            conn.commit()
            conn.close()
            
            if success:
                logger.info(f"Rectification request {request_id} processed by {processed_by}")
            
            return success
            
        except Exception as e:
            logger.error(f"Error processing rectification request: {e}")
            return False
    
    def schedule_data_deletion(self, data_id: str, subject_id: str, data_type: str,
                             purpose: str, retention_days: Optional[int] = None):
        """Schedule data for automatic deletion based on retention policies."""
        try:
            # Determine retention period
            if retention_days is None:
                retention_days = self.retention_policies.get(data_type, {}).get(purpose, 365)
            
            creation_date = datetime.now()
            deletion_date = creation_date + timedelta(days=retention_days)
            
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute("""
                INSERT INTO retention_tracking 
                (data_id, subject_id, data_type, purpose, creation_date, 
                 retention_period, deletion_due_date)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (data_id, subject_id, data_type, purpose,
                 creation_date.isoformat(), retention_days, deletion_date.isoformat()))
            
            conn.commit()
            conn.close()
            
            logger.info(f"Data deletion scheduled for {deletion_date.date()}: {data_id}")
            
        except Exception as e:
            logger.error(f"Error scheduling data deletion: {e}")
            raise
    
    def get_data_due_for_deletion(self) -> List[Dict[str, Any]]:
        """Get list of data items due for deletion."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            current_time = datetime.now().isoformat()
            
            cursor.execute("""
                SELECT data_id, subject_id, data_type, purpose, deletion_due_date
                FROM retention_tracking 
                WHERE deletion_due_date <= ? AND status = 'active'
            """, (current_time,))
            
            results = cursor.fetchall()
            conn.close()
            
            return [
                {
                    "data_id": row[0],
                    "subject_id": row[1],
                    "data_type": row[2],
                    "purpose": row[3],
                    "deletion_due_date": row[4]
                }
                for row in results
            ]
            
        except Exception as e:
            logger.error(f"Error getting data due for deletion: {e}")
            return []
    
    def mark_data_deleted(self, data_id: str) -> bool:
        """Mark data as deleted in retention tracking."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute("""
                UPDATE retention_tracking 
                SET status = 'deleted' 
                WHERE data_id = ?
            """, (data_id,))
            
            success = cursor.rowcount > 0
            conn.commit()
            conn.close()
            
            return success
            
        except Exception as e:
            logger.error(f"Error marking data as deleted: {e}")
            return False
    
    def _restrict_processing(self, subject_id: str, purpose: str):
        """Restrict processing when consent is withdrawn."""
        # This would integrate with your data processing pipelines
        # to stop processing data for the specified subject and purpose
        logger.info(f"Processing restriction applied for subject {subject_id}, purpose {purpose}")
    
    def generate_compliance_report(self, subject_id: Optional[str] = None) -> Dict[str, Any]:
        """Generate GDPR compliance report."""
        try:
            conn = sqlite3.connect(self.db_path)
            
            # Overall consent statistics
            consent_df = pd.read_sql_query("""
                SELECT consent_status, COUNT(*) as count 
                FROM consent_records 
                GROUP BY consent_status
            """, conn)
            
            # Processing activities summary
            processing_df = pd.read_sql_query("""
                SELECT purpose, COUNT(*) as count 
                FROM processing_records 
                GROUP BY purpose
            """, conn)
            
            # Rectification requests
            rectification_df = pd.read_sql_query("""
                SELECT status, COUNT(*) as count 
                FROM rectification_requests 
                GROUP BY status
            """, conn)
            
            # Data retention status
            retention_df = pd.read_sql_query("""
                SELECT status, COUNT(*) as count 
                FROM retention_tracking 
                GROUP BY status
            """, conn)
            
            conn.close()
            
            # Prepare report
            report = {
                "report_timestamp": datetime.now().isoformat(),
                "consent_overview": consent_df.to_dict('records'),
                "processing_activities": processing_df.to_dict('records'),
                "rectification_requests": rectification_df.to_dict('records'),
                "data_retention_status": retention_df.to_dict('records'),
                "compliance_indicators": {
                    "total_consent_records": len(consent_df),
                    "active_processing_purposes": len(processing_df),
                    "pending_rectifications": rectification_df[
                        rectification_df['status'] == 'pending'
                    ]['count'].sum() if 'pending' in rectification_df['status'].values else 0,
                    "data_deletion_compliance": "ON_TRACK"  # Simplified assessment
                }
            }
            
            # Subject-specific report if requested
            if subject_id:
                report["subject_specific"] = self._generate_subject_report(subject_id)
            
            return report
            
        except Exception as e:
            logger.error(f"Error generating compliance report: {e}")
            return {"error": str(e)}
    
    def _generate_subject_report(self, subject_id: str) -> Dict[str, Any]:
        """Generate GDPR compliance report for specific data subject."""
        try:
            conn = sqlite3.connect(self.db_path)
            
            # Subject's consent records
            consent_query = """
                SELECT purpose, consent_status, timestamp, expiry_date 
                FROM consent_records WHERE subject_id = ?
            """
            consent_data = pd.read_sql_query(consent_query, conn, params=(subject_id,))
            
            # Subject's processing records
            processing_query = """
                SELECT purpose, legal_basis, timestamp, retention_period 
                FROM processing_records WHERE subject_id = ?
            """
            processing_data = pd.read_sql_query(processing_query, conn, params=(subject_id,))
            
            # Subject's rectification requests
            rectification_query = """
                SELECT request_id, reason, status, timestamp 
                FROM rectification_requests WHERE subject_id = ?
            """
            rectification_data = pd.read_sql_query(rectification_query, conn, params=(subject_id,))
            
            conn.close()
            
            return {
                "subject_id": subject_id,
                "consent_records": consent_data.to_dict('records'),
                "processing_activities": processing_data.to_dict('records'),
                "rectification_requests": rectification_data.to_dict('records'),
                "data_subject_rights_status": {
                    "can_access": True,
                    "can_rectify": True,
                    "can_erase": len(consent_data) > 0,
                    "can_restrict": True,
                    "can_port": len(processing_data) > 0
                }
            }
            
        except Exception as e:
            logger.error(f"Error generating subject report: {e}")
            return {"error": str(e)}


if __name__ == "__main__":
    # Example usage
    gdpr_manager = GDPRComplianceManager()
    
    # Example: Record consent
    consent_id = gdpr_manager.record_consent(
        subject_id="user_12345",
        purpose="analytics",
        consent_given=True,
        legal_basis="consent",
        processing_details={"data_types": ["behavioral", "demographic"]},
        retention_days=730
    )
    
    print(f"Recorded consent: {consent_id}")
    
    # Example: Check consent status
    status, expiry = gdpr_manager.check_consent_status("user_12345", "analytics")
    print(f"Consent status: {status.value}, expires: {expiry}")
    
    # Example: Data minimization
    original_data = {
        "user_id": "user_12345",
        "name": "John Doe",
        "email": "john@example.com",
        "age": 30,
        "session_id": "sess_789",
        "event_type": "page_view",
        "timestamp": "2025-01-01T10:00:00Z",
        "ip_address": "192.168.1.1",
        "browser": "Chrome",
        "page_url": "/home"
    }
    
    minimized = gdpr_manager.minimize_data(original_data, "analytics", "user_12345")
    print(f"\nData minimization result:")
    print(f"Original fields: {len(original_data)}")
    print(f"Minimized fields: {len(minimized) - 1}")  # Exclude metadata
    
    # Example: Rectification request
    rectification_id = gdpr_manager.handle_rectification_request(
        subject_id="user_12345",
        incorrect_data={"email": "old@example.com"},
        corrected_data={"email": "new@example.com"},
        reason="Email address changed"
    )
    
    print(f"Rectification request: {rectification_id}")
    
    # Example: Schedule data deletion
    gdpr_manager.schedule_data_deletion(
        data_id="data_456",
        subject_id="user_12345",
        data_type="behavioral_data",
        purpose="analytics"
    )
    
    # Generate compliance report
    report = gdpr_manager.generate_compliance_report()
    print(f"\nCompliance Report:")
    print(f"Total consent records: {report['compliance_indicators']['total_consent_records']}")
    print(f"Active processing purposes: {report['compliance_indicators']['active_processing_purposes']}")