"""Pydantic API schemas for typed request and response contracts."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class CommunicationEntry(BaseModel):
    date: str
    channel: str
    summary: str
    outcome: str


class LeadBase(BaseModel):
    full_name: str = Field(..., min_length=1)
    company: str = Field(..., min_length=1)
    email: str = Field(default="")
    phone: str = Field(default="")
    industry: str = Field(default="Technology")
    country: str = Field(default="United States")
    city: str = Field(default="San Francisco")
    lead_source: str = Field(default="Organic Search")
    company_size: str = Field(default="51-200")
    website_visits: int = Field(default=3, ge=0)
    page_views: int = Field(default=6, ge=0)
    time_on_website: int = Field(default=420, ge=0)
    email_engagement: float = Field(default=0.45, ge=0.0, le=1.0)
    previous_interactions: int = Field(default=2, ge=0)
    lead_status: str = Field(default="New")
    pipeline_stage: str = Field(default="Lead Discovery")
    conversion_status: str = Field(default="Not Converted")
    assigned_sales_rep: str = Field(default="Maya Lin")
    created_date: Optional[str] = None
    occupation: str = Field(default="Working Professional")
    lead_origin: str = Field(default="Landing Page Submission")
    last_activity: str = Field(default="Email Opened")
    tags: str = Field(default="Will revert after reading the email")
    lead_quality: str = Field(default="Might be")
    asymmetrique_activity_score: float = Field(default=14.0, ge=0.0, le=20.0)
    asymmetrique_profile_score: float = Field(default=16.0, ge=0.0, le=20.0)


class LeadCreate(LeadBase):
    pass


class LeadUpdate(BaseModel):
    full_name: Optional[str] = None
    company: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    industry: Optional[str] = None
    country: Optional[str] = None
    city: Optional[str] = None
    lead_source: Optional[str] = None
    company_size: Optional[str] = None
    website_visits: Optional[int] = Field(default=None, ge=0)
    page_views: Optional[int] = Field(default=None, ge=0)
    time_on_website: Optional[int] = Field(default=None, ge=0)
    email_engagement: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    previous_interactions: Optional[int] = Field(default=None, ge=0)
    lead_status: Optional[str] = None
    pipeline_stage: Optional[str] = None
    conversion_status: Optional[str] = None
    assigned_sales_rep: Optional[str] = None
    occupation: Optional[str] = None
    lead_origin: Optional[str] = None
    last_activity: Optional[str] = None
    tags: Optional[str] = None
    lead_quality: Optional[str] = None
    asymmetrique_activity_score: Optional[float] = Field(default=None, ge=0.0, le=20.0)
    asymmetrique_profile_score: Optional[float] = Field(default=None, ge=0.0, le=20.0)


class LeadStageUpdate(BaseModel):
    pipeline_stage: str


class LeadOut(LeadBase):
    id: int
    lead_id: str
    created_date: str
    verification_status: str
    missing_fields: List[str]
    communication_history: List[CommunicationEntry]
    conversion_probability: float
    lead_priority: str
    predicted_conversion: bool
    updated_at: str


class LeadDetailOut(BaseModel):
    lead: LeadOut
    activities: List[Dict[str, Any]]
    conversations: List[Dict[str, Any]]
    sentiment_history: List[Dict[str, Any]]
    ai_recommendations: List[str]
    agent_activities: List[Dict[str, Any]]


class WorkflowRunRequest(BaseModel):
    lead_id: Optional[str] = None
    discover_new_lead: bool = False
    simulate_failure: bool = False


class CorrelationRunRequest(BaseModel):
    correlation: float = Field(..., ge=0.0, le=0.95)


class DecisionEvaluateRequest(BaseModel):
    sentiment_available: bool = True
    correlation: Optional[float] = None
    baseline_auc: Optional[float] = None
    enhanced_auc: Optional[float] = None
    p_value: Optional[float] = None


class WhatIfScoreRequest(BaseModel):
    website_visits: int = Field(default=4, ge=0)
    page_views: int = Field(default=8, ge=0)
    time_on_website: int = Field(default=600, ge=0)
    email_engagement: float = Field(default=0.6, ge=0.0, le=1.0)
    previous_interactions: int = Field(default=3, ge=0)
    industry: str = "Technology"
    lead_source: str = "Organic Search"
    company_size: str = "201-500"
    occupation: str = "Working Professional"
    lead_origin: str = "Landing Page Submission"
    last_activity: str = "SMS Sent"
    tags: str = "Will revert after reading the email"
    lead_quality: str = "High in Relevance"
    asymmetrique_activity_score: float = Field(default=15.0, ge=0.0, le=20.0)
    asymmetrique_profile_score: float = Field(default=17.0, ge=0.0, le=20.0)
    country: str = "United States"
    city: str = "San Francisco"


class ReportExportRequest(BaseModel):
    report_type: str
    format: str = Field(default="json", pattern="^(csv|json|pdf)$")
