export type Role = "Medical Coder" | "Administrator" | "Physician";

export interface User {
  id: string;
  name: string;
  email: string;
  role: Role;
  active: boolean;
}

export interface AuthState {
  token: string;
  user: User;
}

export type CaseStatus = "Processing" | "Pending Review" | "Completed";
export type VerificationStatus = "VERIFIED" | "PARENT CODE" | "UNVERIFIED";
export type CodeAction = "Predicted" | "Confirmed" | "Overridden" | "Rejected" | "Submitted";

export interface AttentionSpan {
  startIdx: number;
  endIdx: number;
  weight: number;
}

export interface PredictedCode {
  id: string;
  code: string;
  description: string;
  confidence: number; // 0-100
  verificationStatus: VerificationStatus;
  attentionSpans: AttentionSpan[];
  supportingEvidence: string;
  rejectReason?: string | null;
  userAction?: "confirmed" | "overridden" | "rejected";
  userReason?: string;
  overrideCode?: string;
  overrideReason?: string;
}

export interface CaseItem {
  id: string;
  patientId: string;
  submittedAt: string;
  status: CaseStatus;
  averageConfidence: number;
  dischargeText: string;
  words: string[];
  predictedCodes: PredictedCode[];
  submittedToBilling?: boolean;
  submittedCodes?: Array<{
    code: string;
    action: "confirmed" | "overridden";
    replacesCode?: string | null;
    reason?: string | null;
  }>;
  analysisSource?: "rule_based_demo" | "mock_demo" | string;
  analysisSourceLabel?: string;
  groundTruthCodes?: string[];
  dataSource?: "backend" | "mock";
}

export interface AuditEntry {
  id: string;
  timestamp: string;
  coderName: string;
  caseId: string;
  action: CodeAction;
  codeAffected: string;
  oldValue: string;
  newValue: string;
  dataSource?: "backend" | "mock";
}

export interface SystemSettings {
  auto_accept_threshold: number;
  review_threshold: number;
  model_name: string;
  ontology_version: string;
  sliding_window_size: number;
  sliding_stride: number;
}

export interface SystemUser {
  id: string;
  name: string;
  email: string;
  role: Role;
  active: boolean;
  lastLogin: string;
}

export type Page = "signin" | "dashboard" | "case-review" | "audit-trail" | "admin";

export interface Toast {
  id: string;
  type: "success" | "error" | "warning";
  message: string;
  exiting?: boolean;
}

export interface TestCaseSample {
  documentId: string;
  text: string;
  codes: string[];
}

export interface NavigationState {
  page: Page;
  selectedCaseId?: string;
}
