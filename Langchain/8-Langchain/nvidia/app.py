import json
import os
import tempfile
from typing import List

import numpy as np
import streamlit as st
from dotenv import load_dotenv
from pydantic import BaseModel,Field

from langchain_astradb import AstraDBVectorStore
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_nvidia_ai_endpoints import ChatNVIDIA,NVIDIAEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


load_dotenv()
NVIDIA_API_KEY=os.getenv("NVIDIA_API_KEY","")
ASTRA_DB_API_ENDPOINT=os.getenv("ASTRA_DB_API_ENDPOINT","")
ASTRA_DB_APPLICATION_TOKEN = os.getenv("ASTRA_DB_APPLICATION_TOKEN", "")
ASTRA_DB_COLLECTION_NAME = os.getenv("ASTRA_DB_COLLECTION_NAME", "resume_matcher_vectors")
DEFAULT_MODEL = "moonshotai/kimi-k3.1-pro"

st.set_page_config(
    page_title="AI Resume & JD Matcher (Astra DB)",
    page_icon="🎯",
    layout="centered",
)



class BulletRewrite(BaseModel):
    original_focus:str=Field(description="Brief topic/skill being improved")
    rewritten_bullet:str=Field(
         description="ATS-friendly resume bullet point tailored to the Job Description with strong action verbs"
    )
    

class ResumeMatchAnalysis(BaseModel):
    ats_match_score:int=Field(
        ge=0, le=100, description="Overall match percentage from 0 to 100"
    )
    worth_applying_verdict:str=Field(
        description="Clear verdict: e.g., 'Strong Match – Apply Now', 'Moderate Match – Tailor First', or 'Low Match – Major Gaps'"
    )
    summary_verdict:str=Field(
        description="2-3 sentence candid summary of how well the candidate fits this role"
    )
    matched_skills:List[str]=Field(
        description="Skills, tools, and requirements from the Job Description present in the resume"
    )
    missing_skills: List[str] = Field(
        description="Important skills or keywords from the Job Description missing or weak in the resume"
    )
    tailored_bullet_rewrites: List[BulletRewrite] = Field(
        description="3 rewritten resume bullet points tailored to the Job Description"
    )
    interview_prep_tips: List[str] = Field(
        description="3 specific technical or project talking points to prepare"
    )




