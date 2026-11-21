"""Pydantic v2 contracts for the renal ultrasound research assistant."""
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field


class StrictSchema(BaseModel):
    model_config = ConfigDict(extra='forbid')


class ClinicalFinding(StrictSchema):
    anatomy: str
    attribute: str
    value: str
    laterality: str | None = None
    certainty: str = 'nao_especificada'
    evidence: str = ''


FieldStatus = Literal['presente', 'ausente', 'suspeito', 'incerto', 'nao_mencionado']
ReviewStatus = Literal['pendente', 'revisado', 'aprovado', 'rejeitado']


class ExtractedField(StrictSchema):
    """Auditable value extracted from a report without silent diagnosis."""

    value: str | None = None
    status: FieldStatus = 'nao_mencionado'
    laterality: str | None = None
    certainty: str = 'nao_especificada'
    evidence: str = ''
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class ReportFields(StrictSchema):
    """Fixed research vocabulary for renal ultrasound reports."""

    diagnosis_primary: ExtractedField = Field(default_factory=ExtractedField)
    chronic_kidney_disease: ExtractedField = Field(default_factory=ExtractedField)
    fibrosis_ifta: ExtractedField = Field(default_factory=ExtractedField)
    cortical_echogenicity: ExtractedField = Field(default_factory=ExtractedField)
    cortical_thickness: ExtractedField = Field(default_factory=ExtractedField)
    hydronephrosis: ExtractedField = Field(default_factory=ExtractedField)
    calculus: ExtractedField = Field(default_factory=ExtractedField)
    cyst: ExtractedField = Field(default_factory=ExtractedField)
    mass: ExtractedField = Field(default_factory=ExtractedField)
    obstruction: ExtractedField = Field(default_factory=ExtractedField)
    measurements: dict[str, ExtractedField] = Field(default_factory=dict)
    additional_diagnoses: list[ExtractedField] = Field(default_factory=list)


class ReportAIOutput(StrictSchema):
    """Provider response, kept separate from provenance and review state."""

    fields: ReportFields = Field(default_factory=ReportFields)
    findings: list[ClinicalFinding] = Field(default_factory=list)
    unmapped_text: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ReportExtraction(StrictSchema):
    """Complete batch record for one report and its review lifecycle."""

    report_id: str
    image_id: str = ''
    source_path: str = ''
    original_text: str
    fields: ReportFields = Field(default_factory=ReportFields)
    findings: list[ClinicalFinding] = Field(default_factory=list)
    unmapped_text: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    extractor: str = 'lexical'
    review_status: ReviewStatus = 'pendente'
    reviewer: str = ''
    review_notes: str = ''


class NoteIn(StrictSchema):
    image_id: str = Field(default='', max_length=100)
    observation: str = Field(min_length=1, max_length=10000)


class LunaNoteIn(NoteIn):
    consent_external_processing: bool = False


class ChatIn(StrictSchema):
    question: str = Field(min_length=1, max_length=4000)
    evidence: dict[str, Any] = Field(default_factory=dict)
    consent_external_processing: bool = False


class LLMNoteProposal(StrictSchema):
    suggested: str = Field(min_length=1)
    warnings: list[str] = Field(default_factory=list)


class LunaNoteProposal(LLMNoteProposal):
    model: str
    approved: bool = False


class NormalizedNoteResponse(StrictSchema):
    image_id: str
    original: str
    suggested: str | None = None
    findings: list[ClinicalFinding] = Field(default_factory=list)
    unmapped_text_requires_review: bool = True
    approved: bool = False
    disclaimer: str
    llm_proposal: LunaNoteProposal | None = None


class ChatResponse(StrictSchema):
    answer: str
    model: str
    image_sent: bool
    research_only: bool = True
    evidence_refs: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    regions: list[str] = Field(default_factory=list)
