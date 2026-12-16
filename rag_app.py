"""
Atlas | Document Q&A (RAG) - Streamlit + Groq.

Run:
    pip install streamlit groq pypdf scikit-learn numpy requests beautifulsoup4 lxml pillow
    export GROQ_API_KEY="your_key"      # or put it in .streamlit/secrets.toml
    streamlit run rag_app.py

Pipeline: upload -> extract text -> overlapping chunks -> TF-IDF index (word + bigram)
-> cosine retrieval -> grounded prompt with numbered sources -> streamed answer.
"""

import base64
import hashlib
import html
import io
import ipaddress
import json
import os
import re
import socket
import threading
import time
import xml.etree.ElementTree as ET
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait as futures_wait
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import parse_qs, urljoin, urlparse
from zoneinfo import ZoneInfo

import numpy as np
import requests
import streamlit as st
import urllib3.util.connection as _u3_conn
from bs4 import BeautifulSoup
from groq import Groq
from PIL import Image, ImageOps
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Atlas",
    layout="wide",
    initial_sidebar_state="expanded",
)

EXCLUDED_MODEL_KEYS = ("whisper", "tts", "guard", "safeguard", "orpheus")
DEFAULT_MODEL = "llama-3.1-8b-instant"
IMAGE_EXTS = ("png", "jpg", "jpeg", "webp", "gif")
DOC_EXTS = ("pdf", "txt", "md")
ALL_UPLOAD_EXTS = [*DOC_EXTS, *IMAGE_EXTS]
VISION_MODEL_CANDIDATES = (
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "meta-llama/llama-4-maverick-17b-128e-instruct",
)

# --------------------------------------------------------------------------- #
# Design System CSS — ChatGPT Light Mode Minimalist Interface
# --------------------------------------------------------------------------- #
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
  --bg-main: #FFFFFF;
  --bg-sidebar: #F9F9F9;
  --bg-user-bubble: #F4F4F4;
  --bg-hover: #ECECEC;
  --text-primary: #0D0D0D;
  --text-secondary: #676767;
  --icon-muted: #737373;
  --border-light: #E5E5E5;
  --send-bg: #000000;
  --chat-max-w: 768px;
}

html, body, .stApp, button, input, textarea, select,
.stMarkdown p, .stMarkdown li, [data-testid="stSidebar"] {
  font-family: 'Inter', 'Geist', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
  -webkit-font-smoothing: antialiased;
  color: var(--text-primary);
}

.stApp {
  background-color: var(--bg-main) !important;
  color: var(--text-primary) !important;
  overflow-x: hidden;
}

/* Minimal top header bar: keep sidebar expand toggle accessible, hide only Streamlit menu/actions/footer */
header[data-testid="stHeader"] {
  background: transparent !important;
  pointer-events: none;
}

header[data-testid="stHeader"] button,
[data-testid="stExpandSidebarButton"],
[data-testid="stExpandSidebarButton"] button {
  pointer-events: auto !important;
  visibility: visible !important;
}

[data-testid="stExpandSidebarButton"] button,
[data-testid="stSidebarCollapseButton"] button {
  color: var(--icon-muted) !important;
  border-radius: 8px !important;
  transition: background-color 150ms ease, color 150ms ease;
}

[data-testid="stExpandSidebarButton"] button:hover,
[data-testid="stSidebarCollapseButton"] button:hover {
  background-color: var(--bg-hover) !important;
  color: var(--text-primary) !important;
}

#MainMenu,
footer,
[data-testid="stMainMenu"],
[data-testid="stToolbarActions"] {
  display: none !important;
}

.stMainBlockContainer,
.block-container {
  max-width: var(--chat-max-w) !important;
  margin-left: auto !important;
  margin-right: auto !important;
  padding-top: 1.5rem !important;
  padding-bottom: 1.5rem !important;
  padding-left: 16px !important;
  padding-right: 16px !important;
}

/* ------------------------------------------------------------------------- */
/* Collapsible ChatGPT-style Sidebar (#F9F9F9, 260px)                        */
/* ------------------------------------------------------------------------- */
section[data-testid="stSidebar"] {
  background-color: var(--bg-sidebar) !important;
}

section[data-testid="stSidebar"][data-collapsed="false"] {
  border-right: 1px solid var(--border-light) !important;
  width: 260px !important;
  min-width: 260px !important;
  max-width: min(260px, 85vw) !important;
}

section[data-testid="stSidebar"][data-collapsed="true"] {
  width: 0px !important;
  min-width: 0px !important;
  max-width: 0px !important;
  border-right: none !important;
  overflow: hidden !important;
}

section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {
  padding: 12px 12px 2px 12px !important;
  margin-bottom: 0 !important;
}

section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
  padding: 4px 12px 16px 12px !important;
}

section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
  gap: 0.35rem !important;
}

section[data-testid="stSidebar"] * {
  color: var(--text-primary);
}

section[data-testid="stSidebar"] [data-testid="stElementContainer"],
section[data-testid="stSidebar"] [data-testid="stMarkdown"],
section[data-testid="stSidebar"] [data-testid="stMarkdown"] > div,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
  overflow: visible !important;
  margin-bottom: 0 !important;
}

.sb-brand {
  font-size: 16px;
  font-weight: 600;
  color: var(--text-primary);
  padding: 4px 8px 10px 8px;
  letter-spacing: -0.01em;
}

.sb-section-label {
  font-size: 12px;
  font-weight: 600;
  color: var(--text-secondary);
  padding: 10px 8px 4px 8px;
  margin: 0;
  line-height: 1.4;
}

.sb-muted {
  font-size: 12.5px;
  color: var(--text-secondary);
  padding: 4px 8px;
}

.sb-divider {
  height: 1px;
  background-color: var(--border-light);
  margin: 8px 4px;
}

/* Minimalist sidebar buttons (transparent bg, #ECECEC hover, no colorful pills) */
section[data-testid="stSidebar"] div[data-testid="stButton"] > button,
section[data-testid="stSidebar"] div[data-testid="stDownloadButton"] > button,
section[data-testid="stSidebar"] [data-testid="stPopover"] > button {
  background-color: transparent !important;
  border: none !important;
  border-radius: 8px !important;
  min-height: 36px !important;
  height: auto !important;
  padding: 6px 10px !important;
  font-size: 14px !important;
  font-weight: 400 !important;
  color: var(--text-primary) !important;
  box-shadow: none !important;
  justify-content: flex-start !important;
  text-align: left !important;
  width: 100% !important;
  transition: background-color 150ms ease;
}

section[data-testid="stSidebar"] div[data-testid="stButton"] > button > div,
section[data-testid="stSidebar"] div[data-testid="stDownloadButton"] > button > div,
section[data-testid="stSidebar"] [data-testid="stPopover"] > button > div {
  display: flex !important;
  align-items: center !important;
  justify-content: flex-start !important;
  gap: 8px !important;
  width: 100% !important;
}

section[data-testid="stSidebar"] div[data-testid="stButton"] > button p,
section[data-testid="stSidebar"] div[data-testid="stDownloadButton"] > button p,
section[data-testid="stSidebar"] [data-testid="stPopover"] > button p {
  margin: 0 !important;
  font-size: 14px !important;
  font-weight: 400 !important;
  color: var(--text-primary) !important;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

section[data-testid="stSidebar"] div[data-testid="stButton"] > button:hover,
section[data-testid="stSidebar"] div[data-testid="stDownloadButton"] > button:hover,
section[data-testid="stSidebar"] [data-testid="stPopover"] > button:hover {
  background-color: var(--bg-hover) !important;
}

section[data-testid="stSidebar"] div[data-testid="stButton"] > button[kind="primary"],
section[data-testid="stSidebar"] div[data-testid="stButton"] > button[data-testid="stBaseButton-primary"] {
  background-color: var(--bg-hover) !important;
  font-weight: 500 !important;
}

section[data-testid="stSidebar"] [data-testid="stIconMaterial"] {
  color: var(--icon-muted) !important;
  font-size: 17px !important;
}

/* Sidebar inputs & settings */
section[data-testid="stSidebar"] [data-baseweb="input"],
section[data-testid="stSidebar"] [data-baseweb="select"] > div {
  background-color: #FFFFFF !important;
  border: 1px solid var(--border-light) !important;
  border-radius: 10px !important;
  min-height: 36px !important;
  font-size: 13.5px !important;
}

section[data-testid="stSidebar"] [data-baseweb="input"]:focus-within,
section[data-testid="stSidebar"] [data-baseweb="select"] > div:focus-within {
  border-color: #B4B4B4 !important;
}

section[data-testid="stSidebar"] [data-testid="stExpander"] {
  background-color: transparent !important;
  border: none !important;
  border-top: 1px solid var(--border-light) !important;
  border-radius: 0 !important;
  margin-top: 8px;
}

section[data-testid="stSidebar"] [data-testid="stExpander"] summary {
  padding: 8px 6px !important;
  font-size: 14px !important;
  font-weight: 500 !important;
  color: var(--text-primary) !important;
}

/* Compact doc row inside sidebar */
.sb-doc-row {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 5px 8px;
  border-radius: 8px;
  font-size: 13px;
  color: var(--text-primary);
}

.sb-doc-name {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  font-weight: 500;
}

.sb-doc-meta {
  font-size: 11.5px;
  color: var(--text-secondary);
}

/* ------------------------------------------------------------------------- */
/* Empty Chat Screen ("How can I help you today?")                           */
/* ------------------------------------------------------------------------- */
.empty-hero {
  padding-top: 20vh;
  padding-bottom: 24px;
  text-align: center;
}

.empty-hero h1 {
  font-size: 30px !important;
  font-weight: 600 !important;
  line-height: 1.25 !important;
  letter-spacing: -0.02em !important;
  color: var(--text-primary) !important;
  margin: 0 !important;
}

/* ------------------------------------------------------------------------- */
/* Chat Messages — Pure ChatGPT Light Mode (No cards, no avatars)            */
/* ------------------------------------------------------------------------- */
.stMain div[data-testid="stChatMessage"] {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  border-radius: 0 !important;
  padding: 0 !important;
  margin: 0 0 24px 0 !important;
  gap: 0 !important;
}

/* Remove Streamlit default avatars completely */
.stMain div[data-testid="stChatMessageAvatarUser"],
.stMain div[data-testid="stChatMessageAvatarAssistant"],
.stMain div[data-testid="stChatMessage"] > div:first-child:has([data-testid*="Avatar"]) {
  display: none !important;
}

/* User Message: Right-aligned #F4F4F4 pill bubble, max-width 75%, 22px radius */
.stMain div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  display: flex !important;
  justify-content: flex-end !important;
  width: 100% !important;
}

.stMain div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) > div[data-testid="stChatMessageContent"],
.stMain div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
  flex: 0 1 auto !important;
  width: fit-content !important;
  max-width: 75% !important;
  margin-left: auto !important;
  margin-right: 0 !important;
  background-color: var(--bg-user-bubble) !important;
  border-radius: 22px !important;
  padding: 12px 20px !important;
  color: var(--text-primary) !important;
}

.stMain div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] > div,
.stMain div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stMarkdown"],
.stMain div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stMarkdown"] > div,
.stMain div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stMarkdownContainer"] {
  width: auto !important;
  margin-bottom: 0 !important;
}

.stMain div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] p {
  margin: 0 !important;
  font-size: 16px !important;
  font-weight: 400 !important;
  line-height: 1.65 !important;
  color: var(--text-primary) !important;
}

/* AI Assistant Message: Left-aligned directly on #FFFFFF, full 768px width */
.stMain div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) [data-testid="stChatMessageContent"] {
  width: 100% !important;
  max-width: 100% !important;
  background: transparent !important;
  padding: 4px 0 !important;
  color: var(--text-primary) !important;
}

.stMain div[data-testid="stChatMessage"] p,
.stMain div[data-testid="stChatMessage"] li,
.stMain div[data-testid="stChatMessage"] td,
.stMain div[data-testid="stChatMessage"] th {
  color: var(--text-primary) !important;
  font-size: 16px !important;
  font-weight: 400 !important;
  line-height: 1.65 !important;
}

.stMain div[data-testid="stChatMessage"] h1,
.stMain div[data-testid="stChatMessage"] h2,
.stMain div[data-testid="stChatMessage"] h3,
.stMain div[data-testid="stChatMessage"] h4,
.stMain div[data-testid="stChatMessage"] strong {
  font-weight: 600 !important;
  color: var(--text-primary) !important;
}

.stMain div[data-testid="stChatMessage"] table {
  border-collapse: collapse;
  width: 100%;
  margin: 12px 0;
}

.stMain div[data-testid="stChatMessage"] th,
.stMain div[data-testid="stChatMessage"] td {
  border: 1px solid var(--border-light);
  padding: 8px 12px;
  text-align: left;
}

.stMain div[data-testid="stChatMessage"] th {
  background-color: var(--bg-sidebar);
  font-weight: 600;
}

.stMain div[data-testid="stChatMessage"] pre {
  background-color: #F7F7F8 !important;
  border: 1px solid var(--border-light) !important;
  border-radius: 10px !important;
}

.stMain div[data-testid="stChatMessage"] code {
  background-color: var(--bg-user-bubble);
  color: var(--text-primary);
  border-radius: 5px;
  padding: 2px 5px;
  font-size: 0.9em;
}

/* ------------------------------------------------------------------------- */
/* Minimalist Response Action Icons (17px, #737373, #ECECEC hover, 8px gap)  */
/* ------------------------------------------------------------------------- */
.stMain div[class*="st-key-msg_actions_"] {
  display: flex !important;
  flex-direction: row !important;
  flex-wrap: nowrap !important;
  align-items: center !important;
  gap: 8px !important;
  margin-top: 6px !important;
}

.stMain div[class*="st-key-msg_actions_"] [data-testid="stElementContainer"] {
  width: auto !important;
  flex: 0 0 auto !important;
  display: flex !important;
  align-items: center !important;
}

.stMain div[class*="st-key-msg_actions_"] iframe,
.stMain div[class*="st-key-msg_actions_"] [data-testid="stIFrame"] {
  display: block !important;
  width: 30px !important;
  min-width: 30px !important;
  max-width: 30px !important;
  height: 30px !important;
  border: none !important;
}

.stMain div[class*="st-key-msg_actions_"] button {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  width: 30px !important;
  min-width: 30px !important;
  height: 30px !important;
  min-height: 30px !important;
  padding: 0 !important;
  border-radius: 8px !important;
  color: var(--icon-muted) !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  transition: background-color 150ms ease, color 150ms ease !important;
}

.stMain div[class*="st-key-msg_actions_"] button span[data-testid="stIconMaterial"] {
  font-size: 17px !important;
  color: var(--icon-muted) !important;
}

.stMain div[class*="st-key-msg_actions_"] button:hover {
  background-color: var(--bg-hover) !important;
}

.stMain div[class*="st-key-msg_actions_"] button:hover span[data-testid="stIconMaterial"] {
  color: var(--text-primary) !important;
}

.stMain div[class*="st-key-msg_actions_"] button[kind="primary"] span[data-testid="stIconMaterial"],
.stMain div[class*="st-key-msg_actions_"] button[data-testid="stBaseButton-primary"] span[data-testid="stIconMaterial"] {
  color: var(--text-primary) !important;
}

/* ------------------------------------------------------------------------- */
/* Floating ChatGPT Input Composer (768px max-width, 28px radius, #000 send) */
/* ------------------------------------------------------------------------- */
div[data-testid="stBottom"],
div[data-testid="stBottom"] > div {
  background: linear-gradient(180deg, rgba(255, 255, 255, 0) 0%, #FFFFFF 28%) !important;
}

div[data-testid="stBottom"] [data-testid="stChatInput"],
.stMain div[data-testid="stChatInput"] {
  max-width: var(--chat-max-w) !important;
  width: 100% !important;
  margin-left: auto !important;
  margin-right: auto !important;
  background-color: var(--bg-main) !important;
  border: 1px solid var(--border-light) !important;
  border-radius: 28px !important;
  padding: 6px 10px 6px 14px !important;
  box-shadow: 0 2px 12px rgba(0, 0, 0, 0.06) !important;
}

div[data-testid="stChatInput"] > div,
div[data-testid="stChatInput"] [data-baseweb="textarea"],
div[data-testid="stChatInput"] [data-baseweb="base-input"] {
  background-color: transparent !important;
  border: none !important;
  box-shadow: none !important;
}

div[data-testid="stChatInput"]:focus-within {
  border-color: #D4D4D4 !important;
  box-shadow: 0 4px 16px rgba(0, 0, 0, 0.08) !important;
}

div[data-testid="stChatInput"] textarea {
  color: var(--text-primary) !important;
  font-size: 16px !important;
  line-height: 1.5 !important;
}

div[data-testid="stChatInput"] textarea::placeholder {
  color: var(--text-secondary) !important;
}

div[data-testid="stChatInput"] button[data-testid="stChatInputSubmitButton"] {
  background-color: var(--send-bg) !important;
  color: #FFFFFF !important;
  border-radius: 999px !important;
  width: 34px !important;
  height: 34px !important;
  min-width: 34px !important;
}

div[data-testid="stChatInput"] button[data-testid="stChatInputSubmitButton"]:disabled {
  background-color: #000000 !important;
  opacity: 0.25 !important;
  color: #FFFFFF !important;
}

/* Sources expander & citations */
.stMain [data-testid="stExpander"] {
  background-color: var(--bg-sidebar) !important;
  border: 1px solid var(--border-light) !important;
  border-radius: 12px !important;
  margin-top: 8px;
}

.stMain [data-testid="stExpander"] summary {
  font-size: 13.5px !important;
  font-weight: 500 !important;
  color: var(--text-secondary) !important;
}

.src-card {
  padding: 10px 12px;
  margin: 6px 0;
  border-radius: 8px;
  background-color: var(--bg-main);
  border: 1px solid var(--border-light);
}

.src-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  font-size: 13px;
  font-weight: 600;
  color: var(--text-primary);
}

.src-head a {
  color: var(--text-primary);
  text-decoration: underline;
  text-decoration-color: var(--border-light);
}

.src-score {
  font-size: 12px;
  font-weight: 500;
  color: var(--text-secondary);
  font-variant-numeric: tabular-nums;
}

.src-text {
  font-size: 13px;
  color: var(--text-secondary);
  line-height: 1.55;
  margin-top: 4px;
}

/* Image Download Button */
.stMain div[data-testid="stDownloadButton"] > button {
  background-color: var(--bg-main) !important;
  border: 1px solid var(--border-light) !important;
  border-radius: 10px !important;
  color: var(--text-primary) !important;
  font-size: 13.5px !important;
  font-weight: 500 !important;
  min-height: 36px !important;
}

.stMain div[data-testid="stDownloadButton"] > button:hover {
  background-color: var(--bg-hover) !important;
}

@media (max-width: 768px) {
  .stMainBlockContainer,
  .block-container {
    padding-left: 12px !important;
    padding-right: 12px !important;
  }
  .empty-hero {
    padding-top: 14vh;
  }
  .empty-hero h1 {
    font-size: 24px !important;
  }
  .stMain div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
    max-width: 88% !important;
  }
}
</style>
"""


# --------------------------------------------------------------------------- #
# RAG core + Link, Web Search & Direct Image Engine
# --------------------------------------------------------------------------- #
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
)
URL_RE = re.compile(r"https?://[^\s<>\"'{}\[\]\\^`]+")


@dataclass
class Chunk:
    source: str
    page: int | None
    text: str
    url: str | None = None


def extract_urls(text: str) -> list[str]:
    """Extract unique http(s) URLs from user input."""
    seen: set[str] = set()
    urls: list[str] = []
    for raw in URL_RE.findall(text or ""):
        cleaned = raw.rstrip(".,;:!?)\"'")
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            urls.append(cleaned)
    return urls


_NAT64_NET = ipaddress.IPv6Network("64:ff9b::/96")


def is_safe_public_url(url: str) -> bool:
    """Block non-HTTP(S) schemes and private/loopback/link-local hosts (SSRF guard, NAT64-aware)."""
    try:
        parsed = urlparse(url)
    except Exception:
        return False
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    host = parsed.hostname.strip().lower()
    if host in ("localhost", "localhost.localdomain") or host.endswith(".local"):
        return False
    try:
        infos = socket.getaddrinfo(host, None)
    except Exception:
        return False
    for info in infos:
        addr = info[4][0].split("%")[0]
        try:
            ip = ipaddress.ip_address(addr)
        except ValueError:
            return False
        if isinstance(ip, ipaddress.IPv6Address) and ip in _NAT64_NET:
            ip = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
        if (
            not ip.is_global
            or ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            return False
    return True


def _headers_for(url: str) -> dict[str, str]:
    host = (urlparse(url).hostname or "").lower()
    if host.endswith(("wikipedia.org", "wikimedia.org", "openverse.org")):
        return {"User-Agent": "AtlasRAGBot/1.0 (https://github.com/spdpragadeesh2-creator/day-7)", "Accept-Language": "en-US,en;q=0.9"}
    return {"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"}


_GAI_TLS = threading.local()
if not getattr(_u3_conn.allowed_gai_family, "_is_atlas_tls_gai", False):
    _ORIG_GAI_FAMILY = _u3_conn.allowed_gai_family

    def _tls_gai_family():
        return getattr(_GAI_TLS, "family", None) or _ORIG_GAI_FAMILY()

    _tls_gai_family._is_atlas_tls_gai = True
    _u3_conn.allowed_gai_family = _tls_gai_family


@contextmanager
def _prefer_ipv4():
    prev = getattr(_GAI_TLS, "family", None)
    _GAI_TLS.family = socket.AF_INET
    try:
        yield
    finally:
        _GAI_TLS.family = prev


def safe_get(
    url: str,
    timeout=10,
    max_bytes: int = 4_000_000,
    params: dict | None = None,
    prefer_ipv4: bool = False,
    retry_v4: bool = True,
):
    """Fetch a public URL while validating every redirect target (with optional IPv4 fallback)."""
    current = url
    for _ in range(4):
        if not is_safe_public_url(current):
            raise ValueError(f"Blocked unsafe URL: {current}")
        req_params = params
        params = None
        last_exc = None
        resp = None
        if prefer_ipv4:
            families = (True,)
        elif retry_v4:
            families = (False, True)
        else:
            families = (False,)
        for force_v4 in families:
            try:
                if force_v4:
                    with _prefer_ipv4():
                        resp = requests.get(
                            current,
                            params=req_params,
                            headers=_headers_for(current),
                            timeout=timeout,
                            allow_redirects=False,
                            stream=True,
                        )
                else:
                    resp = requests.get(
                        current,
                        params=req_params,
                        headers=_headers_for(current),
                        timeout=timeout,
                        allow_redirects=False,
                        stream=True,
                    )
                break
            except requests.exceptions.RequestException as exc:
                last_exc = exc
        if resp is None:
            raise last_exc
        if resp.status_code in (301, 302, 303, 307, 308):
            loc = resp.headers.get("Location")
            resp.close()
            if not loc:
                raise ValueError("Redirect without Location header")
            current = urljoin(current, loc)
            continue
        resp.raise_for_status()
        buf = bytearray()
        for chunk in resp.iter_content(chunk_size=65536):
            if not chunk:
                continue
            buf.extend(chunk)
            if len(buf) > max_bytes:
                break
        resp.close()
        return current, resp.headers.get("Content-Type", "").lower(), bytes(buf)
    raise ValueError("Too many redirects")


def _extract_html_content(raw: bytes, base_url: str) -> tuple[str, str, list[tuple[str, str]]]:
    """Return (title, readable_text, [(img_url, alt), ...]) from HTML."""
    soup = BeautifulSoup(raw, "lxml")
    title = (soup.title.string.strip() if soup.title and soup.title.string else "") or urlparse(base_url).netloc

    images: list[tuple[str, str]] = []
    seen_imgs: set[str] = set()
    for meta_attr in (("property", "og:image"), ("name", "twitter:image")):
        tag = soup.find("meta", attrs={meta_attr[0]: meta_attr[1]})
        if tag and tag.get("content"):
            abs_u = urljoin(base_url, tag["content"].strip())
            if abs_u.startswith(("http://", "https://")) and abs_u not in seen_imgs:
                seen_imgs.add(abs_u)
                images.append((abs_u, title))

    for img in soup.find_all("img"):
        src = (img.get("src") or img.get("data-src") or img.get("data-lazy-src") or "").strip()
        if not src or src.startswith("data:") or src.lower().endswith(".svg"):
            continue
        abs_u = urljoin(base_url, src)
        if abs_u.startswith(("http://", "https://")) and abs_u not in seen_imgs:
            seen_imgs.add(abs_u)
            alt = (img.get("alt") or title or "Image").strip()
            images.append((abs_u, alt[:80]))
        if len(images) >= 16:
            break

    for noise in soup(["script", "style", "noscript", "svg", "iframe", "template"]):
        noise.decompose()

    main_el = soup.find("main") or soup.find("article") or soup.body or soup
    parts: list[str] = []
    desc_tag = soup.find("meta", attrs={"name": "description"}) or soup.find("meta", attrs={"property": "og:description"})
    if desc_tag and desc_tag.get("content"):
        parts.append(desc_tag["content"].strip())

    for el in main_el.find_all(["h1", "h2", "h3", "p", "li", "td", "th", "pre"]):
        txt = re.sub(r"\s+", " ", el.get_text(" ", strip=True)).strip()
        if len(txt) >= 15:
            parts.append(txt)

    if len(" ".join(parts)) < 200:
        fallback = re.sub(r"\s+", " ", main_el.get_text(" ", strip=True)).strip()
        if fallback:
            parts = [fallback]

    seen_lines: set[str] = set()
    deduped = []
    for line in parts:
        if line not in seen_lines:
            seen_lines.add(line)
            deduped.append(line)
    return title[:120], "\n".join(deduped), images


def fetch_url_page(url: str, chunk_size: int, overlap: int, timeout=10, max_bytes: int = 4_000_000) -> dict:
    """Fetch a webpage or remote PDF and split its content into searchable chunks."""
    try:
        final_url, ctype, raw = safe_get(url, timeout=timeout, max_bytes=max_bytes)
        chunks: list[Chunk] = []
        images: list[tuple[str, str]] = []
        title = urlparse(final_url).netloc

        if "application/pdf" in ctype or final_url.lower().split("?")[0].endswith(".pdf"):
            reader = PdfReader(io.BytesIO(raw))
            title = final_url.rsplit("/", 1)[-1].split("?")[0] or title
            for i, p in enumerate(reader.pages):
                txt = p.extract_text() or ""
                for piece in split_words(txt, chunk_size, overlap):
                    chunks.append(Chunk(title, i + 1, piece, url=final_url))
        elif "text/html" in ctype or "application/xhtml" in ctype or not ctype:
            title, text, images = _extract_html_content(raw, final_url)
            for piece in split_words(text, chunk_size, overlap):
                chunks.append(Chunk(title, None, piece, url=final_url))
        else:
            text = raw.decode("utf-8", errors="ignore")
            for piece in split_words(text, chunk_size, overlap):
                chunks.append(Chunk(title, None, piece, url=final_url))

        return {"url": final_url, "title": title, "chunks": chunks, "images": images, "error": None}
    except Exception as exc:
        return {"url": url, "title": url, "chunks": [], "images": [], "error": str(exc)}


def retrieve_from_chunks(
    chunks: list[Chunk], query: str, k: int, min_score: float, ensure_top: int = 0
) -> list[tuple[Chunk, float]]:
    """Rank arbitrary chunks with TF-IDF cosine similarity, keeping optional fallback chunks."""
    if not chunks:
        return []
    try:
        vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True, min_df=1)
        matrix = vec.fit_transform([c.text for c in chunks])
        q = vec.transform([query])
        sims = cosine_similarity(q, matrix).ravel()
        order = np.argsort(sims)[::-1][:k]
        hits = [(chunks[i], float(sims[i])) for i in order if sims[i] >= min_score]
    except Exception:
        hits = []
    if not hits and ensure_top > 0:
        hits = [(c, 0.25) for c in chunks[:ensure_top]]
    return hits


def _bing_search_rss(query: str, max_items: int = 5) -> list[dict]:
    """Query Bing Search RSS for live web pages and snippets."""
    try:
        _, _, raw = safe_get(
            "https://www.bing.com/search",
            timeout=(2.5, 3.5),
            params={"q": query, "format": "rss", "mkt": "en-US", "setlang": "en"},
        )
        soup = BeautifulSoup(raw, "lxml-xml")
        out = []
        for item in soup.find_all("item"):
            title = (item.find("title").get_text(strip=True) if item.find("title") else "").strip()
            link = (item.find("link").get_text(strip=True) if item.find("link") else "").strip()
            desc = (item.find("description").get_text(" ", strip=True) if item.find("description") else "").strip()
            pub = (item.find("pubDate").get_text(strip=True) if item.find("pubDate") else "").strip()
            if title and link.startswith(("http://", "https://")):
                out.append({"title": title, "url": link, "snippet": desc, "date": pub})
            if len(out) >= max_items:
                break
        return out
    except Exception:
        return []


def _decode_bing_url(href: str) -> str:
    if "bing.com/ck/a" in href:
        try:
            u = parse_qs(urlparse(href).query).get("u", [""])[0]
            if u.startswith("a1") and len(u) > 2:
                raw_b = u[2:] + "=" * (-len(u[2:]) % 4)
                decoded = base64.urlsafe_b64decode(raw_b).decode("utf-8", errors="ignore")
                if decoded.startswith(("http://", "https://")):
                    return decoded
        except Exception:
            pass
    return href


def _bing_html_search(query: str, max_items: int = 6) -> list[dict]:
    """Query Bing Web Search HTML for organic links, snippets, and instant answer cards."""
    try:
        _, _, raw = safe_get(
            "https://www.bing.com/search",
            timeout=(3.0, 4.5),
            params={"q": query, "mkt": "en-US", "setlang": "en"},
        )
        soup = BeautifulSoup(raw, "lxml")
        out: list[dict] = []

        ans = soup.select_one("#b_results .b_ans")
        if ans:
            ans_txt = re.sub(r"\s+", " ", ans.get_text(" ", strip=True)).strip()
            if len(ans_txt) >= 12 and "feedback" not in ans_txt[:20].lower():
                out.append(
                    {
                        "title": f"Bing Instant Answer — {query[:60]}",
                        "url": f"https://www.bing.com/search?q={requests.utils.quote(query)}",
                        "snippet": ans_txt[:900],
                        "date": "",
                    }
                )

        for li in soup.select("li.b_algo"):
            a = li.select_one("h2 a")
            if not a or not a.get("href"):
                continue
            link = _decode_bing_url(a["href"].strip())
            if not link.startswith(("http://", "https://")):
                continue
            title = a.get_text(" ", strip=True)
            p = li.select_one(".b_caption p") or li.select_one("p")
            desc = re.sub(r"\s+", " ", p.get_text(" ", strip=True)).strip() if p else ""
            if title:
                out.append({"title": title, "url": link, "snippet": desc, "date": ""})
            if len(out) >= max_items:
                break
        return out
    except Exception:
        return []


def _google_news_rss(query: str, max_items: int = 6) -> list[dict]:
    """Query Google News RSS for fresh news and current affairs (lenient XML parser)."""
    try:
        _, _, raw = safe_get(
            "https://news.google.com/rss/search",
            timeout=(3.0, 4.5),
            params={"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"},
            prefer_ipv4=True,
        )
        soup = BeautifulSoup(raw, "lxml-xml")
        out = []
        for item in soup.find_all("item"):
            title = (item.find("title").get_text(strip=True) if item.find("title") else "").strip()
            link = (item.find("link").get_text(strip=True) if item.find("link") else "").strip()
            pub = (item.find("pubDate").get_text(strip=True) if item.find("pubDate") else "").strip()
            src_tag = item.find("source")
            src_name = src_tag.get_text(strip=True) if src_tag else ""
            raw_desc = item.find("description").get_text() if item.find("description") else ""
            desc = re.sub(r"<[^>]+>", " ", raw_desc)
            desc = re.sub(r"\s+", " ", html.unescape(desc)).strip()
            if src_name and src_name.lower() not in desc.lower():
                desc = f"{src_name}: {desc}" if desc else src_name
            if title and link.startswith(("http://", "https://")):
                out.append({"title": title, "url": link, "snippet": desc, "date": pub})
            if len(out) >= max_items:
                break
        return out
    except Exception:
        return []


def _race_first(callables, timeout: float = 5.5):
    """Run callables concurrently and return the first non-empty truthy result."""
    if not callables:
        return None
    pool = ThreadPoolExecutor(max_workers=len(callables))
    try:
        pending = {pool.submit(fn) for fn in callables}
        deadline = timeout
        while pending and deadline > 0:
            t0 = time.monotonic()
            done, pending = futures_wait(pending, timeout=deadline, return_when=FIRST_COMPLETED)
            deadline -= max(0.05, time.monotonic() - t0)
            if not done:
                break
            for fut in done:
                if not fut.exception():
                    res = fut.result()
                    if res:
                        return res
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    return None


def _probe_date_header(url: str, ipv4: bool = False) -> tuple[datetime, str] | None:
    if not is_safe_public_url(url):
        return None
    if ipv4:
        with _prefer_ipv4():
            resp = requests.get(url, headers=_headers_for(url), timeout=(2.5, 3.5), allow_redirects=False)
    else:
        resp = requests.get(url, headers=_headers_for(url), timeout=(2.5, 3.5), allow_redirects=False)
    date_hdr = resp.headers.get("Date")
    resp.close()
    if date_hdr:
        dt = parsedate_to_datetime(date_hdr)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc), url
    return None


_NET_TIME_CACHE = {"offset": None, "src": "", "synced_mono": 0.0}
_NET_TIME_LOCK = threading.Lock()


def _fetch_network_utc() -> tuple[datetime, str]:
    """Return second-accurate live online UTC time (synced from HTTP Date headers, cached 5m)."""
    now_mono = time.monotonic()
    with _NET_TIME_LOCK:
        if _NET_TIME_CACHE["offset"] is not None and (now_mono - _NET_TIME_CACHE["synced_mono"]) < 300.0:
            utc_ts = now_mono + _NET_TIME_CACHE["offset"]
            return datetime.fromtimestamp(utc_ts, tz=timezone.utc), _NET_TIME_CACHE["src"]

    probes = (
        ("https://www.google.com/generate_204", True),
        ("https://timeapi.io/api/Time/current/zone?timeZone=UTC", False),
    )
    res = _race_first([lambda u=u, v4=v4: _probe_date_header(u, v4) for u, v4 in probes], timeout=4.5)
    if res is not None:
        net_dt, src = res
        with _NET_TIME_LOCK:
            _NET_TIME_CACHE["offset"] = net_dt.timestamp() - time.monotonic()
            _NET_TIME_CACHE["src"] = src
            _NET_TIME_CACHE["synced_mono"] = time.monotonic()
        return net_dt, src
    return datetime.now(timezone.utc), ""


_COMMON_PLACES = {
    "india": ("India", "Asia/Kolkata", 20.5937, 78.9629),
    "chennai": ("Chennai, India", "Asia/Kolkata", 13.0827, 80.2707),
    "delhi": ("New Delhi, India", "Asia/Kolkata", 28.6139, 77.2090),
    "mumbai": ("Mumbai, India", "Asia/Kolkata", 19.0760, 72.8777),
    "bengaluru": ("Bengaluru, India", "Asia/Kolkata", 12.9716, 77.5946),
    "bangalore": ("Bengaluru, India", "Asia/Kolkata", 12.9716, 77.5946),
    "hyderabad": ("Hyderabad, India", "Asia/Kolkata", 17.3850, 78.4867),
    "kolkata": ("Kolkata, India", "Asia/Kolkata", 22.5726, 88.3639),
    "tokyo": ("Tokyo, Japan", "Asia/Tokyo", 35.6762, 139.6503),
    "japan": ("Tokyo, Japan", "Asia/Tokyo", 35.6762, 139.6503),
    "london": ("London, United Kingdom", "Europe/London", 51.5072, -0.1276),
    "uk": ("London, United Kingdom", "Europe/London", 51.5072, -0.1276),
    "new york": ("New York, United States", "America/New_York", 40.7128, -74.0060),
    "los angeles": ("Los Angeles, United States", "America/Los_Angeles", 34.0522, -118.2437),
    "san francisco": ("San Francisco, United States", "America/Los_Angeles", 37.7749, -122.4194),
    "chicago": ("Chicago, United States", "America/Chicago", 41.8781, -87.6298),
    "singapore": ("Singapore", "Asia/Singapore", 1.3521, 103.8198),
    "dubai": ("Dubai, UAE", "Asia/Dubai", 25.2048, 55.2708),
    "paris": ("Paris, France", "Europe/Paris", 48.8566, 2.3522),
    "berlin": ("Berlin, Germany", "Europe/Berlin", 52.5200, 13.4050),
    "sydney": ("Sydney, Australia", "Australia/Sydney", -33.8688, 151.2093),
    "toronto": ("Toronto, Canada", "America/Toronto", 43.6532, -79.3832),
    "seoul": ("Seoul, South Korea", "Asia/Seoul", 37.5665, 126.9780),
    "beijing": ("Beijing, China", "Asia/Shanghai", 39.9042, 116.4074),
}


def _geocode_place(place: str) -> dict | None:
    """Resolve a city/country name to latitude, longitude, and IANA timezone (instant common lookup + Open-Meteo)."""
    q = (place or "").strip()
    if not q:
        return None
    key = q.lower()
    for ck, (label, tz, lat, lon) in _COMMON_PLACES.items():
        if ck in key:
            return {"name": label, "timezone": tz, "latitude": lat, "longitude": lon}
    try:
        _, _, raw = safe_get(
            "https://geocoding-api.open-meteo.com/v1/search",
            timeout=(2.5, 3.5),
            params={"name": q, "count": 1, "language": "en", "format": "json"},
        )
        results = json.loads(raw.decode("utf-8", errors="ignore")).get("results") or []
        if results:
            return results[0]
    except Exception:
        pass
    return None


def fetch_live_network_time(place: str = "") -> list[Chunk]:
    """Fetch live online date & time from HTTP servers and convert to local and requested timezones."""
    net_utc, probe_src = _fetch_network_utc()
    local_tz = datetime.now().astimezone().tzinfo
    local_dt = net_utc.astimezone(local_tz)
    src_note = f"verified online via {probe_src}" if probe_src else "system clock"
    lines = [
        f"Current Local Date & Time ({src_note}): {local_dt.strftime('%A, %B %d, %Y at %I:%M:%S %p (%H:%M:%S) %Z UTC%z')}",
        f"Current UTC Date & Time: {net_utc.strftime('%A, %B %d, %Y at %H:%M:%S UTC')}",
    ]

    if place:
        loc = _geocode_place(place)
        if loc and loc.get("timezone"):
            tz_name = loc["timezone"]
            label = ", ".join(p for p in (loc.get("name"), loc.get("admin1"), loc.get("country")) if p)
            try:
                target_dt = net_utc.astimezone(ZoneInfo(tz_name))
                lines.append(
                    f"Current Date & Time in {label} ({tz_name}): "
                    f"{target_dt.strftime('%A, %B %d, %Y at %I:%M:%S %p (%H:%M:%S) %Z UTC%z')}"
                )
            except Exception:
                try:
                    _, _, traw = safe_get(
                        "https://timeapi.io/api/Time/current/zone",
                        timeout=5,
                        params={"timeZone": tz_name},
                    )
                    tdata = json.loads(traw.decode("utf-8", errors="ignore"))
                    lines.append(
                        f"Current Date & Time in {label} ({tz_name}): "
                        f"{tdata.get('dayOfWeek', '')}, {tdata.get('date', '')} at {tdata.get('time', '')}"
                    )
                except Exception:
                    pass

    return [
        Chunk(
            "Verified Live Online Date & Time",
            None,
            "\n".join(lines),
            url=probe_src or "https://timeapi.io",
        )
    ]


_WMO_CODES = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Depositing rime fog",
    51: "Light drizzle", 53: "Moderate drizzle", 55: "Dense drizzle",
    61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
    71: "Slight snow", 73: "Moderate snow", 75: "Heavy snow",
    80: "Rain showers", 81: "Moderate showers", 82: "Violent showers",
    95: "Thunderstorm", 96: "Thunderstorm with hail", 99: "Severe thunderstorm with hail",
}


def _weather_open_meteo(place: str) -> list[Chunk]:
    loc = _geocode_place(place)
    if not loc:
        return []
    _, _, raw = safe_get(
        "https://api.open-meteo.com/v1/forecast",
        timeout=(4.0, 5.5),
        params={
            "latitude": loc["latitude"],
            "longitude": loc["longitude"],
            "current": "temperature_2m,relative_humidity_2m,apparent_temperature,wind_speed_10m,weather_code",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code",
            "forecast_days": 3,
            "timezone": loc.get("timezone", "auto"),
        },
        prefer_ipv4=True,
    )
    data = json.loads(raw.decode("utf-8", errors="ignore"))
    cur = data.get("current", {})
    daily = data.get("daily", {})
    label = ", ".join(p for p in (loc.get("name"), loc.get("admin1"), loc.get("country")) if p)
    cond = _WMO_CODES.get(cur.get("weather_code"), f"Code {cur.get('weather_code')}")
    lines = [
        f"Live Weather in {label} (as of {cur.get('time', 'now')} {data.get('timezone_abbreviation', '')}):",
        f"Condition: {cond} | Temperature: {cur.get('temperature_2m')}°C (Feels like {cur.get('apparent_temperature')}°C) | Humidity: {cur.get('relative_humidity_2m')}% | Wind: {cur.get('wind_speed_10m')} km/h",
    ]
    dates = daily.get("time", [])
    tmax = daily.get("temperature_2m_max", [])
    tmin = daily.get("temperature_2m_min", [])
    rain = daily.get("precipitation_probability_max", [])
    dcodes = daily.get("weather_code", [])
    for i, d in enumerate(dates):
        dcond = _WMO_CODES.get(dcodes[i], "") if i < len(dcodes) else ""
        lines.append(
            f"Forecast {d}: {dcond}, High {tmax[i] if i < len(tmax) else '?'}°C / Low {tmin[i] if i < len(tmin) else '?'}°C, Rain prob {rain[i] if i < len(rain) else '?'}%"
        )
    return [Chunk(f"Open-Meteo Live Weather — {label}", None, "\n".join(lines), url="https://open-meteo.com")]


def _weather_wttr(place: str) -> list[Chunk]:
    _, _, raw = safe_get(f"https://wttr.in/{requests.utils.quote(place)}", timeout=(4.5, 7.5), params={"format": "j1"}, retry_v4=False)
    j = json.loads(raw.decode("utf-8", errors="ignore"))
    cur = (j.get("current_condition") or [{}])[0]
    if not cur:
        return []
    desc = ((cur.get("weatherDesc") or [{}])[0]).get("value", "")
    txt = (
        f"Live Weather in {place}: {desc} | Temp {cur.get('temp_C')}°C "
        f"(Feels like {cur.get('FeelsLikeC')}°C) | Humidity {cur.get('humidity')}% | Wind {cur.get('windspeedKmph')} km/h"
    )
    return [Chunk(f"Live Weather — {place}", None, txt, url="https://wttr.in")]


def fetch_live_weather(place: str) -> list[Chunk]:
    """Race Open-Meteo (IPv4 + default) and wttr.in concurrently for fast live weather."""
    return _race_first([lambda: _weather_open_meteo(place), lambda: _weather_wttr(place)], timeout=10.0) or []


def _format_fx_rates(rates: dict, query: str, updated: str, src_url: str, scale: float = 1.0) -> list[Chunk]:
    tokens = set(re.findall(r"\b[A-Z]{3}\b", (query or "").upper()))
    majors = ["USD", "INR", "EUR", "GBP", "JPY", "AUD", "CAD", "AED", "SGD", "CNY", "CHF"]
    norm = {}
    for k, v in rates.items():
        try:
            norm[str(k).upper()] = float(v)
        except (TypeError, ValueError):
            continue
    picks = [c for c in [*tokens, *majors] if c in norm]
    seen: set[str] = set()
    ordered = [c for c in picks if not (c in seen or seen.add(c))][:12]
    if not ordered:
        return []
    pairs = ", ".join(f"1 USD = {norm[c] * scale:.4f} {c}" for c in ordered)
    text = f"Live Foreign Exchange Rates (Updated: {updated or 'live'}):\n{pairs}"
    return [Chunk("Live Currency Exchange Rates", None, text, url=src_url)]


def fetch_live_currency(query: str) -> list[Chunk]:
    """Race multiple live FX APIs concurrently for reliable exchange rates."""
    def _er():
        _, _, raw = safe_get("https://open.er-api.com/v6/latest/USD", timeout=(3.5, 4.5), max_bytes=200_000, retry_v4=False)
        data = json.loads(raw.decode("utf-8", errors="ignore"))
        return _format_fx_rates(data.get("rates") or {}, query, data.get("time_last_update_utc", ""), "https://www.exchangerate-api.com")

    def _er_v4():
        _, _, raw = safe_get("https://open.er-api.com/v6/latest/USD", timeout=(3.5, 4.5), max_bytes=200_000, prefer_ipv4=True)
        data = json.loads(raw.decode("utf-8", errors="ignore"))
        return _format_fx_rates(data.get("rates") or {}, query, data.get("time_last_update_utc", ""), "https://www.exchangerate-api.com")

    def _coinbase_fx():
        _, _, raw = safe_get("https://api.coinbase.com/v2/exchange-rates?currency=USD", timeout=(3.5, 4.5), max_bytes=400_000, prefer_ipv4=True)
        rates = (json.loads(raw.decode("utf-8", errors="ignore")).get("data") or {}).get("rates") or {}
        return _format_fx_rates(rates, query, "live", "https://www.coinbase.com")

    def _jsdelivr():
        _, _, raw = safe_get("https://cdn.jsdelivr.net/npm/@fawazahmed0/currency-api@latest/v1/currencies/usd.json", timeout=(3.5, 5.0), max_bytes=400_000, retry_v4=False)
        data = json.loads(raw.decode("utf-8", errors="ignore"))
        return _format_fx_rates(data.get("usd") or {}, query, data.get("date", ""), "https://github.com/fawazahmed0/exchange-api")

    return _race_first([_er, _er_v4, _coinbase_fx, _jsdelivr], timeout=8.0) or []


_CRYPTO_SYMBOLS = {
    "bitcoin": ("BTC", "btc-bitcoin"),
    "btc": ("BTC", "btc-bitcoin"),
    "ethereum": ("ETH", "eth-ethereum"),
    "eth": ("ETH", "eth-ethereum"),
    "solana": ("SOL", "sol-solana"),
    "sol": ("SOL", "sol-solana"),
    "dogecoin": ("DOGE", "doge-dogecoin"),
    "doge": ("DOGE", "doge-dogecoin"),
    "ripple": ("XRP", "xrp-xrp"),
    "xrp": ("XRP", "xrp-xrp"),
    "cardano": ("ADA", "ada-cardano"),
    "ada": ("ADA", "ada-cardano"),
    "litecoin": ("LTC", "ltc-litecoin"),
    "ltc": ("LTC", "ltc-litecoin"),
    "bnb": ("BNB", "bnb-binance-coin"),
    "toncoin": ("TON", "ton-toncoin"),
    "ton": ("TON", "ton-toncoin"),
}


def fetch_live_crypto(target: str) -> list[Chunk]:
    """Race Coinbase, CoinPaprika, jsDelivr currency-api, and CoinGecko concurrently for live crypto prices."""
    q = (target or "bitcoin").strip()
    sym_pair = next((v for k, v in _CRYPTO_SYMBOLS.items() if k in q.lower()), None)
    tasks = []
    if sym_pair:
        sym, paprika_id = sym_pair
        def _coinbase():
            _, _, raw = safe_get("https://api.coinbase.com/v2/exchange-rates", timeout=(3.5, 4.5), params={"currency": sym}, prefer_ipv4=True)
            rates = (json.loads(raw.decode("utf-8", errors="ignore")).get("data") or {}).get("rates") or {}
            if not rates.get("USD"):
                return []
            usd = float(rates["USD"])
            inr = float(rates["INR"]) if rates.get("INR") else None
            eur = float(rates["EUR"]) if rates.get("EUR") else None
            line = f"{sym}: ${usd:,.2f} USD"
            if inr is not None:
                line += f" | ₹{inr:,.2f} INR"
            if eur is not None:
                line += f" | €{eur:,.2f} EUR"
            return [Chunk("Coinbase Live Crypto Prices", None, line, url=f"https://www.coinbase.com/price/{sym.lower()}")]

        def _paprika():
            _, _, raw = safe_get(f"https://api.coinpaprika.com/v1/tickers/{paprika_id}", timeout=(3.5, 5.0), retry_v4=False)
            pdata = json.loads(raw.decode("utf-8", errors="ignore"))
            q_usd = ((pdata.get("quotes") or {}).get("USD")) or {}
            if q_usd.get("price") is None:
                return []
            price = float(q_usd["price"])
            chg24 = q_usd.get("percent_change_24h")
            chg_s = f" (24h: {chg24:+.2f}%)" if isinstance(chg24, (int, float)) else ""
            line = f"{pdata.get('name', sym)} ({sym}): ${price:,.2f} USD{chg_s}"
            return [Chunk("CoinPaprika Live Crypto Prices", None, line, url=f"https://coinpaprika.com/coin/{paprika_id}/")]

        def _jsdelivr_crypto():
            _, _, raw = safe_get(
                f"https://cdn.jsdelivr.net/npm/@fawazahmed0/currency-api@latest/v1/currencies/{sym.lower()}.json",
                timeout=(3.5, 5.0),
                max_bytes=200_000,
                retry_v4=False,
            )
            data = json.loads(raw.decode("utf-8", errors="ignore"))
            rates = data.get(sym.lower()) or {}
            if not rates.get("usd"):
                return []
            usd = float(rates["usd"])
            inr = float(rates["inr"]) if rates.get("inr") else None
            eur = float(rates["eur"]) if rates.get("eur") else None
            line = f"{sym} ({data.get('date', 'live')}): ${usd:,.2f} USD"
            if inr is not None:
                line += f" | ₹{inr:,.2f} INR"
            if eur is not None:
                line += f" | €{eur:,.2f} EUR"
            return [Chunk("Live Crypto Prices", None, line, url="https://github.com/fawazahmed0/exchange-api")]

        tasks.extend([_coinbase, _paprika, _jsdelivr_crypto])

    def _coingecko():
        _, _, sraw = safe_get("https://api.coingecko.com/api/v3/search", timeout=(3.5, 4.5), params={"query": q}, retry_v4=False)
        coins = json.loads(sraw.decode("utf-8", errors="ignore")).get("coins") or []
        ids = [c["id"] for c in coins[:3] if c.get("id")] or ["bitcoin", "ethereum"]
        _, _, praw = safe_get(
            "https://api.coingecko.com/api/v3/simple/price",
            timeout=(3.5, 4.5),
            params={"ids": ",".join(ids), "vs_currencies": "usd,inr,eur", "include_24hr_change": "true"},
            retry_v4=False,
        )
        pdata = json.loads(praw.decode("utf-8", errors="ignore"))
        lines = []
        for cid, info in pdata.items():
            chg = info.get("usd_24h_change")
            chg_s = f" (24h: {chg:+.2f}%)" if isinstance(chg, (int, float)) else ""
            lines.append(f"{cid}: ${info.get('usd', '?')} USD | ₹{info.get('inr', '?')} INR | €{info.get('eur', '?')} EUR{chg_s}")
        return [Chunk("CoinGecko Live Crypto Prices", None, "\n".join(lines), url="https://www.coingecko.com")] if lines else []

    if not tasks:
        tasks.append(_coingecko)
    return _race_first(tasks, timeout=8.0) or []


def _wikipedia_search(query: str, max_items: int = 2) -> list[dict]:
    """Fallback encyclopedic lookup via Wikipedia API."""
    try:
        _, _, raw = safe_get(
            "https://en.wikipedia.org/w/api.php",
            timeout=(2.5, 3.5),
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": max_items,
                "format": "json",
            },
            prefer_ipv4=True,
        )
        items = json.loads(raw.decode("utf-8", errors="ignore")).get("query", {}).get("search", [])
        out = []
        for it in items:
            title = it.get("title", "")
            snippet = re.sub(r"<[^>]+>", "", it.get("snippet", ""))
            url = f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"
            out.append({"title": f"{title} — Wikipedia", "url": url, "snippet": snippet, "date": ""})
        return out
    except Exception:
        return []


_STOPWORDS = {
    "what", "when", "where", "which", "who", "how", "the", "and", "for", "with", "from",
    "this", "that", "today", "now", "current", "live", "latest", "tell", "give", "show",
    "right", "time", "date", "rate", "price",
}


def _filter_relevant_items(query: str, items: list[dict], strict_if_live: bool = False) -> list[dict]:
    """Drop unrelated spam/junk results (e.g. obfuscated search links) that share zero query terms."""
    tokens = [w for w in re.findall(r"[a-z0-9]{3,}", (query or "").lower()) if w not in _STOPWORDS]
    if not tokens:
        return items
    matched = [
        it for it in items
        if any(tok in f"{it.get('title', '')} {it.get('snippet', '')} {it.get('url', '')}".lower() for tok in tokens)
    ]
    if matched:
        return matched
    return [] if strict_if_live else items


def collect_web_knowledge(
    query: str,
    is_news: bool,
    chunk_size: int,
    overlap: int,
    top_k: int,
    min_score: float,
    realtime_type: str = "general",
    target_place: str = "",
) -> list[tuple[Chunk, float]]:
    """Search online across multiple engines + live real-time feeds, crawl websites, and rank hits."""
    rt = (realtime_type or "general").lower()
    place = (target_place or "").strip()

    pool = ThreadPoolExecutor(max_workers=4)
    try:
        f_bing_html = pool.submit(_bing_html_search, query, 6)
        f_news = pool.submit(_google_news_rss, query, 6)
        f_time = pool.submit(fetch_live_network_time, place if rt == "date_time" else "")
        f_extra = None
        if rt == "weather" and place:
            f_extra = pool.submit(fetch_live_weather, place)
        elif rt == "currency":
            f_extra = pool.submit(fetch_live_currency, f"{query} {place}")
        elif rt == "crypto":
            f_extra = pool.submit(fetch_live_crypto, place or query)

        futs = [f_bing_html, f_news, f_time] + ([f_extra] if f_extra is not None else [])
        futures_wait(futs, timeout=14.0)
        bing_html = f_bing_html.result() if f_bing_html.done() and not f_bing_html.exception() else []
        news_results = f_news.result() if f_news.done() and not f_news.exception() else []
        live_chunks: list[Chunk] = []
        if f_time.done() and not f_time.exception():
            live_chunks.extend(f_time.result())
        if f_extra is not None and f_extra.done() and not f_extra.exception():
            live_chunks.extend(f_extra.result())
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    if is_news or rt == "news":
        combined = news_results + bing_html
    else:
        combined = bing_html + news_results
    if not combined and (not live_chunks or rt not in ("date_time", "weather", "currency", "crypto")):
        combined = _bing_search_rss(query, 5) or _wikipedia_search(query, 2)

    has_rt_answer = rt in ("date_time", "weather", "currency", "crypto") and bool(live_chunks)
    combined = _filter_relevant_items(f"{query} {place}".strip(), combined, strict_if_live=has_rt_answer)
    crawl_limit = 2 if has_rt_answer else 3
    snippet_chunks: list[Chunk] = []
    crawl_urls: list[str] = []
    seen_urls: set[str] = set()
    for item in combined:
        u = item["url"]
        if u not in seen_urls:
            seen_urls.add(u)
            if (
                "news.google.com/rss/articles" not in u
                and "bing.com/search?" not in u
                and len(crawl_urls) < crawl_limit
            ):
                crawl_urls.append(u)
        body = f"{item['title']}. {item['snippet']}".strip()
        if item.get("date"):
            body = f"[{item['date']}] {body}"
        if body:
            snippet_chunks.append(Chunk(item["title"], None, body, url=u))

    crawled_chunks: list[Chunk] = []
    if crawl_urls:
        cpool = ThreadPoolExecutor(max_workers=3)
        try:
            cfuts = [
                cpool.submit(fetch_url_page, u, chunk_size, overlap, (2.5, 4.0), 1_200_000)
                for u in crawl_urls
            ]
            futures_wait(cfuts, timeout=5.5)
            for fut in cfuts:
                if fut.done() and not fut.exception():
                    page = fut.result()
                    if page["chunks"]:
                        crawled_chunks.extend(page["chunks"][:6])
        finally:
            cpool.shutdown(wait=False, cancel_futures=True)

    live_hits = [(c, 0.98) for c in live_chunks]
    ranked_crawled = retrieve_from_chunks(crawled_chunks, query, max(top_k, 5), min_score, ensure_top=4)
    merged = live_hits + ranked_crawled + [(c, 0.50) for c in snippet_chunks[:4]]
    return merged[: max(top_k + 4, 8)]


def _bing_image_candidates(query: str, limit: int = 12) -> list[tuple[str, str]]:
    try:
        _, _, raw = safe_get("https://www.bing.com/images/search", timeout=8, params={"q": query})
        text = raw.decode("utf-8", errors="ignore")
        urls = re.findall(r'murl&quot;:&quot;(https?://[^&]+?)&quot;', text)
        if not urls:
            urls = re.findall(r'"murl":"(https?://[^"]+?)"', text)
        return [(html.unescape(u), query) for u in urls[:limit]]
    except Exception:
        return []


def _openverse_candidates(query: str, limit: int = 8) -> list[tuple[str, str]]:
    try:
        _, _, raw = safe_get(
            "https://api.openverse.org/v1/images/",
            timeout=8,
            params={"q": query, "page_size": limit},
        )
        items = json.loads(raw.decode("utf-8", errors="ignore")).get("results", [])
        return [(it["url"], it.get("title") or query) for it in items if it.get("url")]
    except Exception:
        return []


def _wikimedia_candidates(query: str, limit: int = 6) -> list[tuple[str, str]]:
    try:
        _, _, raw = safe_get(
            "https://commons.wikimedia.org/w/api.php",
            timeout=8,
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": query,
                "gsrnamespace": 6,
                "gsrlimit": limit,
                "prop": "imageinfo",
                "iiprop": "url|mime|size",
                "format": "json",
            },
        )
        pages = json.loads(raw.decode("utf-8", errors="ignore")).get("query", {}).get("pages", {})
        out = []
        for p in pages.values():
            info = (p.get("imageinfo") or [{}])[0]
            mime = info.get("mime", "")
            u = info.get("url", "")
            if u and mime.startswith("image/") and "svg" not in mime:
                out.append((u, p.get("title", "").replace("File:", "") or query))
        return out
    except Exception:
        return []


def _download_valid_image(candidate: tuple[str, str], idx: int, base_slug: str) -> dict | None:
    url, title = candidate
    try:
        max_bytes = 8_000_000
        final_url, ctype, raw = safe_get(url, timeout=6, max_bytes=max_bytes)
        if not raw or len(raw) >= max_bytes:
            return None
        if not ctype.startswith("image/") and not final_url.lower().split("?")[0].endswith(
            (".jpg", ".jpeg", ".png", ".webp", ".gif")
        ):
            return None
        with Image.open(io.BytesIO(raw)) as im:
            im.load()  # Force full decode so truncated/corrupted image streams are rejected here
            w, h = im.size
            if w < 120 or h < 120:
                return None
            fmt = (im.format or "PNG").upper()
            fmt_map = {
                "JPEG": ("image/jpeg", "jpg"),
                "JPG": ("image/jpeg", "jpg"),
                "PNG": ("image/png", "png"),
                "WEBP": ("image/webp", "webp"),
                "GIF": ("image/gif", "gif"),
            }
            if fmt in fmt_map:
                mime, ext = fmt_map[fmt]
                out_bytes = raw
            else:
                buf = io.BytesIO()
                im.convert("RGB").save(buf, format="PNG")
                out_bytes = buf.getvalue()
                mime, ext = "image/png", "png"
        return {
            "bytes": out_bytes,
            "mime": mime,
            "filename": f"{base_slug}_{idx}.{ext}",
            "title": (title or "Image")[:80],
            "source_url": final_url,
            "width": w,
            "height": h,
        }
    except Exception:
        return None


def _web_page_image_candidates(query: str, limit: int = 12) -> list[tuple[str, str]]:
    """Search web links for a query and extract direct <img> / og:image URLs from those pages."""
    web_results = _bing_search_rss(query, max_items=3)
    if not web_results:
        return []
    urls = [item["url"] for item in web_results[:3]]
    candidates: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        pages = list(pool.map(lambda u: fetch_url_page(u, 200, 20), urls))
    for page in pages:
        for img_url, alt in page.get("images", []):
            candidates.append((img_url, alt or page.get("title") or query))
            if len(candidates) >= limit:
                return candidates
    return candidates


def collect_direct_images(
    image_query: str, count: int = 4, attached_images: list[tuple[str, str]] | None = None
) -> list[dict]:
    """Search across image feeds and website links, download, validate, and return direct images."""
    count = max(1, min(int(count or 4), 6))
    candidates: list[tuple[str, str]] = list(attached_images or [])

    if image_query:
        with ThreadPoolExecutor(max_workers=4) as pool:
            f_bing = pool.submit(_bing_image_candidates, image_query, 12)
            f_ov = pool.submit(_openverse_candidates, image_query, 6)
            f_wm = pool.submit(_wikimedia_candidates, image_query, 5)
            f_web = pool.submit(_web_page_image_candidates, image_query, 10)
            candidates.extend(f_bing.result())
            candidates.extend(f_ov.result())
            candidates.extend(f_wm.result())
            candidates.extend(f_web.result())

    deduped: list[tuple[str, str]] = []
    seen: set[str] = set()
    for u, t in candidates:
        if u not in seen:
            seen.add(u)
            deduped.append((u, t))

    slug = re.sub(r"[^a-z0-9]+", "_", (image_query or "atlas_image").lower()).strip("_")[:32] or "atlas_image"
    verified: list[dict] = []
    batch = deduped[: max(count * 4, 16)]
    if not batch:
        return []

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda pair: _download_valid_image(pair[1], pair[0] + 1, slug), enumerate(batch)))
    for item in results:
        if item is not None:
            item["filename"] = f"{slug}_{len(verified) + 1}.{item['filename'].rsplit('.', 1)[-1]}"
            verified.append(item)
            if len(verified) >= count:
                break
    return verified


def is_image_name(name: str) -> bool:
    return "." in name and name.lower().rsplit(".", 1)[-1] in IMAGE_EXTS


def prepare_vision_data_url(raw: bytes, max_dim: int = 1600) -> tuple[str, bytes]:
    """Validate an uploaded image with Pillow, normalize orientation/size, and encode a data URI."""
    img = Image.open(io.BytesIO(raw))
    img.load()
    if getattr(img, "is_animated", False):
        img.seek(0)
    img = ImageOps.exif_transpose(img)
    if max(img.size) > max_dim:
        img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

    has_alpha = img.mode in ("RGBA", "LA") or ("transparency" in img.info)
    if has_alpha:
        rgba = img if img.mode == "RGBA" else img.convert("RGBA")
        buf = io.BytesIO()
        rgba.save(buf, format="PNG", optimize=True)
        out_bytes = buf.getvalue()
        mime = "image/png"
        if len(out_bytes) > 2_800_000:
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[3])
            buf = io.BytesIO()
            bg.save(buf, format="JPEG", quality=85, optimize=True)
            out_bytes = buf.getvalue()
            mime = "image/jpeg"
    else:
        rgb = img if img.mode == "RGB" else img.convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=88, optimize=True)
        out_bytes = buf.getvalue()
        if len(out_bytes) > 2_800_000:
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=72, optimize=True)
            out_bytes = buf.getvalue()
        mime = "image/jpeg"

    b64 = base64.b64encode(out_bytes).decode("ascii")
    return f"data:{mime};base64,{b64}", out_bytes


def is_vision_model(model_id: str) -> bool:
    low = (model_id or "").lower()
    return any(tok in low for tok in ("vision", "llama-4", "llama4", "scout", "maverick"))


def pick_vision_model(client: Groq, selected_model: str, available_models: list[str] | None = None) -> str:
    """Return selected_model if vision-capable, otherwise pick an active Groq Vision model."""
    if is_vision_model(selected_model):
        return selected_model
    pool = list(available_models or [])
    if not pool:
        try:
            pool = [
                m.id
                for m in client.models.list().data
                if getattr(m, "active", True) and not any(k in m.id.lower() for k in EXCLUDED_MODEL_KEYS)
            ]
        except Exception:
            pool = []
    for cand in VISION_MODEL_CANDIDATES:
        if cand in pool:
            return cand
    for mid in pool:
        if is_vision_model(mid):
            return mid
    return VISION_MODEL_CANDIDATES[0]


def plan_query(
    client: Groq,
    model: str,
    question: str,
    history: list[dict],
    has_docs: bool,
    urls: list[str],
    has_web_history: bool,
    has_uploaded_images: bool = False,
) -> dict:
    """Use the LLM to understand natural intent (live web search, date/time, weather, FX, links, images)."""
    now_str = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    recent_ctx = "\n".join(f"{m['role']}: {m['content'][:220]}" for m in history[-4:])
    planner_system = (
        "You are a query router for Atlas. Atlas can:\n"
        "1. Read attached URLs directly.\n"
        "2. Search live websites, news, verified live online date/time, weather, exchange rates, crypto/prices, and current events when need_web_search=true.\n"
        "3. Automatically search websites, download real image files, and display them directly in the chat UI "
        "with Download buttons whenever want_images=true.\n"
        "4. Read, understand, and extract/transcribe text from images uploaded or attached by the user when use_uploaded_images=true.\n\n"
        "Rules:\n"
        "- ALWAYS set need_web_search=true when the user asks for today's date, current day/time, current time in a city/country, "
        "weather/forecast, live prices (stocks, gold, fuel, crypto), currency conversion, news, current affairs, sports scores, "
        "recent events/releases, current role holders, or anything needing live internet search—EVEN IF local documents are uploaded "
        "(unless the user is explicitly asking only about their uploaded document or attached image).\n"
        "- Classify realtime_type as one of: 'date_time', 'weather', 'currency', 'crypto', 'news', 'general', or 'none'.\n"
        "- Set target_place to the relevant city/country/location or coin/currency symbol when applicable (else '').\n"
        "- Set use_uploaded_images=true when user-uploaded/attached images are available and the user asks about, "
        "refers to, translates, summarizes, or wants text extracted/read from an uploaded/attached image, photo, screenshot, or diagram.\n"
        "- NEVER set want_images=true when the user is asking to read, describe, answer from, or extract text from their own uploaded/attached image.\n"
        "- Set want_images=true for requests asking Atlas to find/show/fetch pictures, photos, wallpapers, drawings, "
        "or logos from online websites.\n"
        "- If the user ONLY wants web images (e.g. 'give me the panda image', 'show me lions', 'bmw m4 pic'), "
        "set want_images=true and need_web_search=false.\n"
        "- If the user asks for BOTH factual/news info AND web images, set both need_web_search=true and want_images=true.\n"
        "- Output ONLY valid JSON.\n\n"
        "Examples:\n"
        'Query: "what is today\'s date and time right now?" -> '
        '{"need_web_search": true, "search_query": "current date and time today", "is_news": false, "realtime_type": "date_time", "target_place": "", "want_images": false, "image_query": "", "image_count": 4, "use_web_history": false, "use_uploaded_images": false}\n'
        'Query: "what is the current time and weather in Tokyo?" -> '
        '{"need_web_search": true, "search_query": "current time and weather in Tokyo", "is_news": false, "realtime_type": "weather", "target_place": "Tokyo", "want_images": false, "image_query": "", "image_count": 4, "use_web_history": false, "use_uploaded_images": false}\n'
        'Query: "show me pictures of golden retrievers" -> '
        '{"need_web_search": false, "search_query": "", "is_news": false, "realtime_type": "none", "target_place": "", "want_images": true, "image_query": "golden retriever", "image_count": 4, "use_web_history": false, "use_uploaded_images": false}\n'
        'Query: "extract the text from this image" (with uploaded image available) -> '
        '{"need_web_search": false, "search_query": "", "is_news": false, "realtime_type": "none", "target_place": "", "want_images": false, "image_query": "", "image_count": 4, "use_web_history": false, "use_uploaded_images": true}\n'
        'Query: "what is the latest news on AI?" -> '
        '{"need_web_search": true, "search_query": "latest AI news", "is_news": true, "realtime_type": "news", "target_place": "", "want_images": false, "image_query": "", "image_count": 4, "use_web_history": false, "use_uploaded_images": false}'
    )
    planner_prompt = (
        f"Local system clock (unverified): {now_str}\n"
        f"Local text documents uploaded: {has_docs}\n"
        f"User-uploaded/attached images available: {has_uploaded_images}\n"
        f"URLs in current message: {urls}\n"
        f"Previously visited URLs in session: {has_web_history}\n"
        f"Recent conversation:\n{recent_ctx or '(none)'}\n\n"
        f"User query: {question}\n\n"
        "Return JSON with keys: need_web_search, search_query, is_news, realtime_type, target_place, want_images, image_query, image_count, use_web_history, use_uploaded_images."
    )
    fallback = {
        "need_web_search": (not has_docs and not has_uploaded_images and not urls and not has_web_history),
        "search_query": URL_RE.sub("", question).strip() or question,
        "is_news": False,
        "realtime_type": "general",
        "target_place": "",
        "want_images": False,
        "image_query": "",
        "image_count": 4,
        "use_web_history": has_web_history and not urls,
        "use_uploaded_images": has_uploaded_images and not urls,
    }
    msgs = [
        {"role": "system", "content": planner_system},
        {"role": "user", "content": planner_prompt},
    ]
    raw = ""
    for use_json_mode in (True, False):
        try:
            kwargs = {"model": model, "messages": msgs, "temperature": 0.0, "max_tokens": 300}
            if use_json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            resp = client.chat.completions.create(**kwargs)
            raw = (resp.choices[0].message.content or "").strip()
            break
        except Exception:
            if not use_json_mode:
                return fallback
    try:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            return fallback
        parsed = json.loads(match.group(0))
        want_img = bool(parsed.get("want_images", False))
        img_q = str(parsed.get("image_query") or "").strip()
        if want_img and not img_q and not urls:
            img_q = URL_RE.sub("", question).strip() or question
        rt = str(parsed.get("realtime_type") or "general").strip().lower()
        if rt not in ("date_time", "weather", "currency", "crypto", "news", "general", "none"):
            rt = "general"
        return {
            "need_web_search": bool(parsed.get("need_web_search", fallback["need_web_search"])),
            "search_query": str(parsed.get("search_query") or fallback["search_query"]).strip(),
            "is_news": bool(parsed.get("is_news", rt == "news")),
            "realtime_type": rt,
            "target_place": str(parsed.get("target_place") or "").strip(),
            "want_images": want_img,
            "image_query": img_q,
            "image_count": max(1, min(int(parsed.get("image_count") or 4), 6)),
            "use_web_history": bool(parsed.get("use_web_history", fallback["use_web_history"])),
            "use_uploaded_images": bool(parsed.get("use_uploaded_images", fallback["use_uploaded_images"]))
            if has_uploaded_images
            else False,
        }
    except Exception:
        return fallback


def read_file(name: str, data: bytes) -> list[tuple[int | None, str]]:
    """Return a list of (page_number_or_None, text)."""
    if is_image_name(name):
        return []
    ext = name.lower().rsplit(".", 1)[-1]
    if ext == "pdf":
        reader = PdfReader(io.BytesIO(data))
        return [(i + 1, (p.extract_text() or "")) for i, p in enumerate(reader.pages)]
    return [(None, data.decode("utf-8", errors="ignore"))]


def split_words(text: str, size: int, overlap: int) -> list[str]:
    words = re.sub(r"\s+", " ", text).strip().split(" ")
    if not words or words == [""]:
        return []
    step = max(size - overlap, 1)
    out = []
    for start in range(0, len(words), step):
        piece = words[start : start + size]
        if len(piece) >= 12 or start == 0:
            out.append(" ".join(piece))
        if start + size >= len(words):
            break
    return out


@st.cache_resource(show_spinner=False)
def build_index(signature: str, files: tuple, size: int, overlap: int):
    """files: tuple of (name, bytes). signature only keys the cache."""
    chunks: list[Chunk] = []
    doc_stats: dict[str, dict] = {}
    for name, data in files:
        if is_image_name(name):
            doc_stats[name] = {
                "pages": None,
                "chunks": 0,
                "status": "image",
                "error": None,
            }
            continue
        try:
            pages = read_file(name, data)
            page_count = len(pages) if name.lower().endswith(".pdf") else None
            file_chunks = 0
            for page, text in pages:
                for piece in split_words(text, size, overlap):
                    chunks.append(Chunk(name, page, piece))
                    file_chunks += 1
            doc_stats[name] = {
                "pages": page_count,
                "chunks": file_chunks,
                "status": "indexed" if file_chunks > 0 else "empty",
                "error": None if file_chunks > 0 else "No extractable text found.",
            }
        except Exception as exc:
            doc_stats[name] = {
                "pages": None,
                "chunks": 0,
                "status": "error",
                "error": str(exc),
            }
    if not chunks:
        return {"chunks": [], "vec": None, "matrix": None, "doc_stats": doc_stats}
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True, min_df=1)
    matrix = vec.fit_transform([c.text for c in chunks])
    return {"chunks": chunks, "vec": vec, "matrix": matrix, "doc_stats": doc_stats}


def retrieve(index, query: str, k: int, min_score: float):
    if not index or not index.get("vec") or index.get("matrix") is None:
        return []
    q = index["vec"].transform([query])
    sims = cosine_similarity(q, index["matrix"]).ravel()
    order = np.argsort(sims)[::-1][:k]
    return [(index["chunks"][i], float(sims[i])) for i in order if sims[i] >= min_score]


def build_messages(
    question,
    hits,
    history,
    strict,
    has_docs,
    has_web_context=False,
    image_count=0,
    vision_images: list[dict] | None = None,
):
    now_str = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z (%A)")
    context_blocks = "\n\n".join(
        f"[{n}] ({c.source}{f', page {c.page}' if c.page else ''}{f' | {c.url}' if c.url else ''})\n{c.text}"
        for n, (c, _) in enumerate(hits, 1)
    )

    if hits:
        if has_docs and not has_web_context:
            rule = (
                "Answer only from the numbered context passages. If the context does not contain the answer, "
                "say that the documents do not cover it."
                if strict
                else "Prefer the numbered context passages. If you add general knowledge, say so clearly."
            )
        else:
            rule = (
                "Use the numbered live web, real-time data, attached links, and document context passages as your "
                "primary source of truth (over any older training memory). State exact dates, times, numbers, and live details "
                "clearly and cite supporting passages inline as [1], [2]."
            )
        system = (
            f"You are Atlas, an intelligent document and web research assistant. Current local date/time: {now_str}.\n"
            + rule
            + " Cite supporting passages inline as [1], [2]. Be clear, structured, and helpful.\n\nContext:\n"
            + context_blocks
        )
    elif vision_images:
        system = (
            f"You are Atlas, a multimodal document, image, and research assistant. Current local date/time: {now_str}. "
            "Answer directly and accurately based on the visual contents and text in the user's attached image(s)."
        )
    else:
        system = (
            f"You are Atlas, a helpful, concise assistant. Current local date/time: {now_str}. "
            "No document or web passages matched, so answer helpfully from general knowledge."
        )

    if vision_images:
        img_names = ", ".join(img.get("name", "image") for img in vision_images)
        system += (
            f"\n\nIMAGE READER & TEXT EXTRACTION: You can directly see {len(vision_images)} image(s) attached by the user "
            f"({img_names}). Read every visual detail carefully to answer the user's request. "
            "If the user asks to extract, transcribe, read, copy, or OCR text from the image(s), output ALL visible text "
            "accurately and verbatim (preserving structure, headings, tables, numbers, and line breaks cleanly); "
            "if no text is present in the image(s), say so clearly."
        )

    if image_count > 0:
        system += (
            f"\n\nCRITICAL UI RULE: {image_count} real downloadable image(s) have ALREADY been extracted from websites "
            "and are displayed directly below your message with Download buttons. NEVER output URLs, links, markdown "
            "links [text](url), or say that you cannot show images. Just briefly describe what is shown."
        )

    if vision_images:
        user_content: str | list[dict] = [
            {"type": "text", "text": question},
            *({"type": "image_url", "image_url": {"url": img["data_url"]}} for img in vision_images),
        ]
    else:
        user_content = question

    return [{"role": "system", "content": system}, *history, {"role": "user", "content": user_content}]


# --------------------------------------------------------------------------- #
# Groq helpers (preserved)
# --------------------------------------------------------------------------- #
def get_api_key() -> str:
    try:
        secret = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        secret = ""
    return secret or os.getenv("GROQ_API_KEY", "")


@st.cache_data(ttl=600, show_spinner=False)
def list_models(api_key: str) -> list[str]:
    client = Groq(api_key=api_key)
    ids = [
        m.id
        for m in client.models.list().data
        if getattr(m, "active", True) and not any(k in m.id.lower() for k in EXCLUDED_MODEL_KEYS)
    ]
    return sorted(ids)


def stream_answer(client, model, messages, temperature):
    stream = client.chat.completions.create(model=model, messages=messages, temperature=temperature, stream=True)
    for event in stream:
        if not event.choices:
            continue
        delta = event.choices[0].delta.content
        if delta:
            yield delta


# --------------------------------------------------------------------------- #
# Session & Document helpers
# --------------------------------------------------------------------------- #
def init_state():
    defaults = {
        "messages": [],
        "docs": [],
        "web_pages": {},
        "chat_sessions": [],
        "active_session_id": None,
        "feedback": {},
        "uploader_nonce": 0,
        "api_key_override": "",
        "top_k": 4,
        "min_score": 0.05,
        "strict": True,
        "chunk_size": 220,
        "chunk_overlap": 40,
        "memory_turns": 10,
        "pending_prompt": None,
        "pending_images": [],
        "session_images": [],
        "regenerate_idx": None,
    }
    for key, val in defaults.items():
        st.session_state.setdefault(key, val)


def save_current_session():
    """Archive the active conversation into chat_sessions if it has messages."""
    msgs = st.session_state.messages
    if not msgs:
        return
    title = next((m["content"].strip().splitlines()[0][:42] for m in msgs if m["role"] == "user"), "New chat")
    sid = st.session_state.active_session_id or hashlib.sha256(
        f"{title}-{len(msgs)}-{datetime.now().timestamp()}".encode()
    ).hexdigest()[:10]
    st.session_state.active_session_id = sid
    entry = {
        "id": sid,
        "title": title or "New chat",
        "messages": list(msgs),
        "web_pages": dict(st.session_state.web_pages),
        "session_images": list(st.session_state.session_images),
    }
    sessions = [s for s in st.session_state.chat_sessions if s["id"] != sid]
    sessions.insert(0, entry)
    st.session_state.chat_sessions = sessions[:25]


def start_new_chat():
    save_current_session()
    st.session_state.messages = []
    st.session_state.web_pages = {}
    st.session_state.session_images = []
    st.session_state.feedback = {}
    st.session_state.active_session_id = None
    st.session_state.pending_prompt = None
    st.session_state.pending_images = []
    st.session_state.regenerate_idx = None


def ingest_uploaded_files(uploaded_files) -> int:
    """Merge newly uploaded documents or images into session_state.docs without duplicates."""
    if not uploaded_files:
        return 0
    existing = {(d["name"], d["hash"]) for d in st.session_state.docs}
    added = 0
    for f in uploaded_files:
        data = f.getvalue()
        digest = hashlib.sha256(data).hexdigest()
        if (f.name, digest) in existing:
            continue
        ext = f.name.lower().rsplit(".", 1)[-1] if "." in f.name else "txt"
        data_url = None
        if is_image_name(f.name):
            try:
                data_url, data = prepare_vision_data_url(data)
            except Exception as exc:
                st.warning(f"Could not read image '{f.name}': {exc}")
                continue
        entry = {
            "id": f"{f.name}-{digest[:10]}",
            "name": f.name,
            "ext": ext,
            "data": data,
            "size_kb": max(1, round(len(data) / 1024)),
            "hash": digest,
        }
        if data_url:
            entry["data_url"] = data_url
        st.session_state.docs.append(entry)
        existing.add((f.name, digest))
        added += 1
    return added


def split_and_ingest_chat_files(uploaded_files) -> tuple[int, list[dict]]:
    """Send text docs to sidebar Docs and return validated image dicts for chat-attached images."""
    if not uploaded_files:
        return 0, []
    doc_files = [f for f in uploaded_files if not is_image_name(f.name)]
    img_files = [f for f in uploaded_files if is_image_name(f.name)]
    added_docs = ingest_uploaded_files(doc_files) if doc_files else 0
    chat_images: list[dict] = []
    for f in img_files:
        raw = f.getvalue()
        digest = hashlib.sha256(raw).hexdigest()
        try:
            data_url, clean_bytes = prepare_vision_data_url(raw)
        except Exception as exc:
            st.warning(f"Could not read image '{f.name}': {exc}")
            continue
        chat_images.append(
            {
                "name": f.name,
                "hash": digest,
                "bytes": clean_bytes,
                "data_url": data_url,
            }
        )
    return added_docs, chat_images


def collect_session_images() -> list[dict]:
    """Gather unique validated images from the current chat session and sidebar uploads."""
    collected: list[dict] = []
    seen: set[str] = set()
    for img in st.session_state.get("session_images", []):
        key = img.get("hash") or img.get("name", "")
        if key not in seen and img.get("data_url"):
            seen.add(key)
            collected.append(img)
    for doc in st.session_state.get("docs", []):
        if not is_image_name(doc["name"]):
            continue
        key = doc.get("hash") or doc.get("name", "")
        if key in seen:
            continue
        data_url = doc.get("data_url")
        img_bytes = doc["data"]
        if not data_url:
            try:
                data_url, img_bytes = prepare_vision_data_url(doc["data"])
            except Exception:
                continue
        seen.add(key)
        collected.append({"name": doc["name"], "hash": key, "bytes": img_bytes, "data_url": data_url})
    return collected


def remember_session_images(images: list[dict]):
    """Keep recently attached chat images in session state for follow-up questions."""
    if not images:
        return
    existing = {img.get("hash") or img.get("name") for img in st.session_state.session_images}
    for img in images:
        key = img.get("hash") or img.get("name")
        if key not in existing:
            st.session_state.session_images.append(img)
            existing.add(key)
    st.session_state.session_images = st.session_state.session_images[-6:]


def render_user_images(images: list[dict]):
    """Display compact thumbnails for images attached by the user in chat."""
    if not images:
        return
    cols_per_row = min(len(images), 3)
    for start in range(0, len(images), cols_per_row):
        row = images[start : start + cols_per_row]
        cols = st.columns(len(row))
        for offset, img in enumerate(row):
            with cols[offset]:
                st.image(img["bytes"], caption=img.get("name"), width=240)


def remove_doc(doc_id: str):
    st.session_state.docs = [d for d in st.session_state.docs if d["id"] != doc_id]


def render_sources(hits):
    top = max((s for _, s in hits), default=1.0) or 1.0
    blocks = []
    for n, (chunk, score) in enumerate(hits, 1):
        title_esc = html.escape(chunk.source)
        page_str = f", p. {chunk.page}" if chunk.page else ""
        if chunk.url and is_safe_public_url(chunk.url):
            domain = html.escape(urlparse(chunk.url).netloc or chunk.url)
            url_esc = html.escape(chunk.url, quote=True)
            label = f'<a href="{url_esc}" target="_blank" rel="noopener noreferrer">{title_esc}</a> ({domain}){page_str}'
        else:
            label = f"{title_esc}{page_str}"
        preview = html.escape(chunk.text[:420]) + ("..." if len(chunk.text) > 420 else "")
        blocks.append(
            f'<div class="src-card"><div class="src-head"><span>[{n}] {label}</span>'
            f'<span class="src-score">{score:.2f}</span></div>'
            f'<div class="src-text">{preview}</div></div>'
        )
    st.markdown("".join(blocks), unsafe_allow_html=True)


def render_copy_icon(text: str, uid: str):
    """Render a minimalist 17px Lucide Copy button that writes to clipboard and shows a checkmark."""
    safe_json = json.dumps(text).replace("</", "<\\/")
    snippet = f"""
    <!DOCTYPE html><html><head><style>
    html,body{{margin:0;padding:0;background:transparent;overflow:hidden;}}
    button{{
      width:30px;height:30px;border:none;border-radius:8px;background:transparent;
      color:#737373;cursor:pointer;display:flex;align-items:center;justify-content:center;
      padding:0;transition:background-color 150ms ease,color 150ms ease;
    }}
    button:hover{{background:#ECECEC;color:#0D0D0D;}}
    </style></head><body>
    <button id="btn_{uid}" title="Copy" aria-label="Copy response">
      <svg id="ico_{uid}" width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
        <rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect>
        <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path>
      </svg>
    </button>
    <script>
    const txt = {safe_json};
    const btn = document.getElementById("btn_{uid}");
    const ico = document.getElementById("ico_{uid}");
    const copySvg = ico.innerHTML;
    const checkSvg = '<polyline points="20 6 9 17 4 12"></polyline>';
    btn.addEventListener("click", async () => {{
      try {{
        await navigator.clipboard.writeText(txt);
      }} catch (e) {{
        const ta = document.createElement("textarea");
        ta.value = txt;
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        ta.remove();
      }}
      ico.innerHTML = checkSvg;
      btn.style.color = "#0D0D0D";
      btn.title = "Copied!";
      setTimeout(() => {{
        ico.innerHTML = copySvg;
        btn.style.color = "#737373";
        btn.title = "Copy";
      }}, 1800);
    }});
    </script></body></html>
    """
    st.iframe(snippet, width=32, height=30)


def render_images_grid(images: list[dict], key_prefix: str):
    """Render fetched website images directly with local download buttons."""
    if not images:
        return
    cols_per_row = min(len(images), 2)
    for start in range(0, len(images), cols_per_row):
        row = images[start : start + cols_per_row]
        cols = st.columns(len(row))
        for offset, img in enumerate(row):
            idx = start + offset
            with cols[offset]:
                try:
                    st.image(img["bytes"], caption=img.get("title"), width="stretch")
                except Exception:
                    st.warning(f"Could not render image: {img.get('filename', 'image')}")
                    continue
                st.download_button(
                    "Download",
                    data=img["bytes"],
                    file_name=img["filename"],
                    mime=img["mime"],
                    icon=":material/download:",
                    key=f"{key_prefix}_img_{idx}",
                    width="stretch",
                )


def export_markdown(messages) -> str:
    lines = ["# Conversation export", ""]
    for m in messages:
        lines.append(f"**{'You' if m['role'] == 'user' else 'Assistant'}**\n\n{m['content']}\n")
        for n, (c, s) in enumerate(m.get("sources", []), 1):
            url_note = f" — {c.url}" if getattr(c, "url", None) else ""
            lines.append(f"- Source {n}: {c.source}" + (f", page {c.page}" if c.page else "") + f" (score {s:.2f}){url_note}")
        if m.get("user_images"):
            lines.append(f"- User attached image(s): {', '.join(i.get('name', 'image') for i in m['user_images'])}")
        if m.get("images"):
            lines.append(f"- Images attached: {len(m['images'])} downloadable image(s)")
        lines.append("")
    return "\n".join(lines)


def generate_reply(
    question: str,
    api_key: str,
    model_id: str,
    temperature: float,
    index,
    has_docs: bool,
    attached_user_images: list[dict] | None = None,
    available_models: list[str] | None = None,
):
    """Run RAG, image reader/OCR, attached-link extraction, online search, and image fetching."""
    client = Groq(api_key=api_key)
    recent = deque(
        ({"role": m["role"], "content": m["content"]} for m in st.session_state.messages),
        maxlen=st.session_state.memory_turns,
    )
    history_list = list(recent)
    urls = extract_urls(question)
    has_web_history = bool(st.session_state.web_pages)
    session_imgs = collect_session_images()
    has_uploaded_images = bool(attached_user_images or session_imgs)

    with st.chat_message("assistant"):
        try:
            plan = plan_query(
                client,
                model_id,
                question,
                history_list,
                has_docs,
                urls,
                has_web_history,
                has_uploaded_images=has_uploaded_images,
            )
            vision_images: list[dict] = []
            if attached_user_images:
                plan["use_uploaded_images"] = True
                plan["want_images"] = False
                vision_images = list(attached_user_images)[:4]
            elif session_imgs and (
                plan.get("use_uploaded_images")
                or (not has_docs and not plan.get("need_web_search") and not plan.get("want_images") and not urls)
            ):
                vision_images = session_imgs[-4:]

            hits: list[tuple[Chunk, float]] = []
            attached_images: list[tuple[str, str]] = []
            link_errors: list[str] = []
            has_web_context = False

            # 1. Process links attached directly in the user query
            if urls:
                with st.spinner("Reading attached link(s)..."):
                    with ThreadPoolExecutor(max_workers=min(len(urls), 4)) as pool:
                        pages = list(
                            pool.map(
                                lambda u: fetch_url_page(
                                    u,
                                    st.session_state.chunk_size,
                                    min(st.session_state.chunk_overlap, st.session_state.chunk_size - 10),
                                ),
                                urls,
                            )
                        )
                    link_chunks: list[Chunk] = []
                    for page in pages:
                        if page["error"]:
                            link_errors.append(f"{page['url']}: {page['error']}")
                        else:
                            st.session_state.web_pages[page["url"]] = page
                            link_chunks.extend(page["chunks"])
                            attached_images.extend(page["images"])
                    clean_q = URL_RE.sub("", question).strip() or "summary overview key information"
                    hits.extend(
                        retrieve_from_chunks(
                            link_chunks,
                            clean_q,
                            max(st.session_state.top_k, 5),
                            0.0,
                            ensure_top=5,
                        )
                    )
                    has_web_context = True

            # 2. Check session-cached attached links if this is a follow-up question
            elif plan.get("use_web_history") and st.session_state.web_pages:
                cached_chunks: list[Chunk] = []
                for page in list(st.session_state.web_pages.values())[-3:]:
                    cached_chunks.extend(page["chunks"])
                    attached_images.extend(page.get("images", []))
                hits.extend(
                    retrieve_from_chunks(
                        cached_chunks,
                        question,
                        max(st.session_state.top_k, 4),
                        st.session_state.min_score,
                        ensure_top=3,
                    )
                )
                has_web_context = True

            # 3. Live online search & real-time website collection (date/time, weather, FX, crypto, news, web queries)
            if plan.get("need_web_search"):
                search_q = plan.get("search_query") or question
                with st.spinner("Searching the web..."):
                    web_hits = collect_web_knowledge(
                        search_q,
                        plan.get("is_news", False),
                        st.session_state.chunk_size,
                        min(st.session_state.chunk_overlap, st.session_state.chunk_size - 10),
                        st.session_state.top_k,
                        0.0,
                        realtime_type=plan.get("realtime_type", "general"),
                        target_place=plan.get("target_place", ""),
                    )
                if web_hits:
                    hits.extend(web_hits)
                    has_web_context = True

            # 4. Local uploaded document RAG
            if has_docs and not (plan.get("want_images") and not plan.get("need_web_search") and not urls):
                doc_hits = retrieve(index, question, st.session_state.top_k, st.session_state.min_score)
                hits.extend(doc_hits)

            # 5. Direct downloadable images when user asks for images
            images: list[dict] = []
            if plan.get("want_images"):
                img_q = plan.get("image_query") or ("" if urls else question)
                with st.spinner("Searching websites and downloading images..."):
                    images = collect_direct_images(
                        img_q,
                        count=plan.get("image_count", 4),
                        attached_images=attached_images if (urls or plan.get("use_web_history")) else None,
                    )

            for err in link_errors:
                st.warning(f"Could not read link ({err})")

            if images and not plan.get("need_web_search") and not urls:
                img_label = (plan.get("image_query") or question).strip()
                answer = (
                    f'Here are {len(images)} image(s) for "{img_label}". '
                    "Use the **Download** button beneath any image to save it to your device."
                )
                st.markdown(answer)
            elif plan.get("want_images") and not images and not plan.get("need_web_search") and not urls:
                answer = "I searched online websites for that image request, but could not download valid image files right now. Please try rephrasing your query."
                st.markdown(answer)
            else:
                messages = build_messages(
                    question,
                    hits,
                    history_list,
                    st.session_state.strict,
                    has_docs=has_docs,
                    has_web_context=has_web_context,
                    image_count=len(images),
                    vision_images=vision_images,
                )
                active_model = (
                    pick_vision_model(client, model_id, available_models)
                    if vision_images
                    else model_id
                )

                with st.spinner("Generating response..."):
                    answer = st.write_stream(stream_answer(client, active_model, messages, temperature))
                if images and isinstance(answer, str):
                    lower_ans = answer.lower()
                    if any(
                        phrase in lower_ans
                        for phrase in ("unable to display images", "cannot display images", "text-based assistant")
                    ):
                        img_label = (plan.get("image_query") or question).strip()
                        answer = (
                            f'Here are {len(images)} image(s) for "{img_label}". '
                            "Use the **Download** button beneath any image to save it to your device."
                        )
                    else:
                        answer = re.sub(r"\[([^\]]+)\]\(https?://[^)]+\)", r"\1", answer)
                        answer = URL_RE.sub("", answer).strip()
        except Exception as exc:
            st.error(f"The request failed: {exc}. Check your API key, model choice and rate limits, then try again.")
            st.stop()

        if images:
            render_images_grid(images, f"live_{len(st.session_state.messages)}")

        if hits:
            with st.expander(f"Sources ({len(hits)})"):
                render_sources(hits)
        elif has_docs and not has_web_context and not images and not vision_images:
            st.caption("No passages met the relevance threshold. Lower minimum relevance in Settings to widen retrieval.")
    return answer, hits, images


# --------------------------------------------------------------------------- #
# App — ChatGPT Light Mode Interface
# --------------------------------------------------------------------------- #
init_state()
st.markdown(CSS, unsafe_allow_html=True)
env_api_key = get_api_key()

with st.sidebar:
    st.markdown('<div class="sb-brand">Atlas</div>', unsafe_allow_html=True)

    if st.button("New chat", key="sb_new_chat", icon=":material/edit_square:", width="stretch"):
        start_new_chat()
        st.rerun()

    chat_search = st.text_input(
        "Search chats",
        placeholder="Search chats",
        icon=":material/search:",
        label_visibility="collapsed",
        key="sb_search_chats",
    )

    st.markdown('<div class="sb-divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="sb-section-label">Uploaded Documents</div>', unsafe_allow_html=True)

    with st.popover("Upload files", icon=":material/add:", width="stretch"):
        picked = st.file_uploader(
            "Upload PDF, TXT, Markdown, or Image",
            type=ALL_UPLOAD_EXTS,
            accept_multiple_files=True,
            key=f"sb_uploader_{st.session_state.uploader_nonce}",
            label_visibility="collapsed",
        )
        if picked:
            added = ingest_uploaded_files(picked)
            if added:
                st.session_state.uploader_nonce += 1
                st.rerun()

    # Build index early so sidebar document list shows accurate status/pages
    index, build_error = None, None
    if st.session_state.docs:
        files = tuple((d["name"], d["data"]) for d in st.session_state.docs)
        overlap = min(st.session_state.chunk_overlap, st.session_state.chunk_size - 10)
        sig = hashlib.sha256(
            b"".join(d for _, d in files) + str((st.session_state.chunk_size, overlap)).encode()
        ).hexdigest()
        try:
            with st.spinner("Indexing documents..."):
                index = build_index(sig, files, st.session_state.chunk_size, overlap)
            has_text_docs = any(not is_image_name(d["name"]) for d in st.session_state.docs)
            if index and not index.get("chunks") and has_text_docs:
                build_error = "No readable text was found. Scanned PDFs require OCR."
        except Exception as exc:
            build_error = f"Could not process files: {exc}"

    has_docs = bool(index and index.get("chunks"))
    doc_stats = index.get("doc_stats", {}) if index else {}

    if not st.session_state.docs:
        st.markdown('<div class="sb-muted">No files uploaded</div>', unsafe_allow_html=True)
    else:
        for doc in st.session_state.docs:
            info = doc_stats.get(doc["name"], {})
            pages = info.get("pages")
            chunks = info.get("chunks", 0)
            if info.get("status") == "image" or is_image_name(doc["name"]):
                meta = "Image"
            else:
                meta = f"{pages}p" if pages is not None else f"{chunks} chunks"
            c_doc, c_rm = st.columns([5, 1], vertical_alignment="center")
            with c_doc:
                st.markdown(
                    f'<div class="sb-doc-row">'
                    f'<span class="sb-doc-name" title="{html.escape(doc["name"])}">{html.escape(doc["name"])}</span>'
                    f'<span class="sb-doc-meta">· {html.escape(meta)}</span>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
            with c_rm:
                if st.button("", key=f"rm_{doc['id']}", icon=":material/close:", help="Remove file"):
                    remove_doc(doc["id"])
                    st.rerun()

    if build_error:
        st.error(build_error)

    st.markdown('<div class="sb-divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="sb-section-label">Conversation History</div>', unsafe_allow_html=True)

    q_filter = (chat_search or "").strip().lower()
    if st.session_state.messages:
        cur_title = next(
            (m["content"].strip().splitlines()[0][:36] for m in st.session_state.messages if m["role"] == "user"),
            "Current chat",
        )
        if not q_filter or any(q_filter in m["content"].lower() for m in st.session_state.messages):
            st.button(
                cur_title or "Current chat",
                key="hist_current",
                icon=":material/chat_bubble_outline:",
                type="primary",
                width="stretch",
            )

    archived = [
        s
        for s in st.session_state.chat_sessions
        if s["id"] != st.session_state.active_session_id
        and (not q_filter or q_filter in s["title"].lower() or any(q_filter in m["content"].lower() for m in s["messages"]))
    ]
    if not st.session_state.messages and not archived:
        st.markdown('<div class="sb-muted">No conversations yet</div>', unsafe_allow_html=True)
    else:
        for sess in archived[:12]:
            if st.button(
                sess["title"],
                key=f"sess_{sess['id']}",
                icon=":material/chat_bubble_outline:",
                width="stretch",
            ):
                save_current_session()
                st.session_state.messages = list(sess["messages"])
                st.session_state.web_pages = dict(sess.get("web_pages", {}))
                st.session_state.session_images = list(sess.get("session_images", []))
                st.session_state.pending_images = []
                st.session_state.active_session_id = sess["id"]
                st.session_state.feedback = {}
                st.rerun()

    # Settings pinned at bottom of sidebar
    with st.expander("Settings", icon=":material/settings:"):
        entered_key = st.text_input(
            "Groq API Key",
            value=st.session_state.api_key_override,
            type="password",
            placeholder="Configured via env" if env_api_key else "Enter gsk_...",
        )
        st.session_state.api_key_override = entered_key
        api_key = entered_key.strip() or env_api_key

        models, model_error = [], None
        if api_key:
            try:
                models = list_models(api_key)
            except Exception as exc:
                model_error = str(exc)

        if models:
            default_i = models.index(DEFAULT_MODEL) if DEFAULT_MODEL in models else 0
            model_id = st.selectbox("Model", models, index=default_i)
        else:
            model_id = DEFAULT_MODEL
            st.selectbox("Model", [DEFAULT_MODEL], index=0, disabled=True)
            if model_error:
                st.error(f"Could not load models: {model_error}")

        temperature = st.slider("Temperature", 0.0, 1.5, 0.20, 0.05)
        st.session_state.top_k = st.slider("Passages per question", 1, 10, st.session_state.top_k)
        st.session_state.min_score = st.slider("Minimum relevance", 0.0, 0.5, st.session_state.min_score, 0.01)
        st.session_state.strict = st.toggle("Answer only from documents", value=st.session_state.strict)
        st.session_state.chunk_size = st.slider("Chunk size (words)", 80, 500, st.session_state.chunk_size, 10)
        st.session_state.chunk_overlap = st.slider("Overlap (words)", 0, 150, st.session_state.chunk_overlap, 5)
        st.session_state.memory_turns = st.slider("Conversation memory", 2, 20, st.session_state.memory_turns, 2)

        if st.session_state.messages:
            st.download_button(
                "Export chat",
                export_markdown(st.session_state.messages),
                "conversation.md",
                "text/markdown",
                icon=":material/download:",
                width="stretch",
            )

# --------------------------------------------------------------------------- #
# Centered 768px Conversation Workspace
# --------------------------------------------------------------------------- #
regen_idx = st.session_state.regenerate_idx
if regen_idx is not None and 0 < regen_idx < len(st.session_state.messages):
    st.session_state.regenerate_idx = None
    prev_user = st.session_state.messages[regen_idx - 1]
    user_prompt = prev_user["content"]
    st.session_state.pending_images = list(prev_user.get("user_images", []))
    st.session_state.messages = st.session_state.messages[: regen_idx - 1]
    st.session_state.pending_prompt = user_prompt

is_empty_chat = not st.session_state.messages and not st.session_state.pending_prompt

if is_empty_chat:
    st.markdown(
        '<div class="empty-hero"><h1>How can I help you today?</h1></div>',
        unsafe_allow_html=True,
    )
    centered_col = st.container()
    with centered_col:
        composer_val = st.chat_input(
            "Ask anything",
            accept_file="multiple",
            file_type=ALL_UPLOAD_EXTS,
            key="empty_chat_input",
        )
else:
    for idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            if msg.get("user_images"):
                render_user_images(msg["user_images"])
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                if msg.get("images"):
                    render_images_grid(msg["images"], f"chat_{idx}")
                if msg.get("sources"):
                    with st.expander(f"Sources ({len(msg['sources'])})"):
                        render_sources(msg["sources"])
                fb = st.session_state.feedback.get(idx)
                with st.container(horizontal=True, gap=None, key=f"msg_actions_{idx}"):
                    render_copy_icon(msg["content"], f"c_{idx}")
                    if st.button("", key=f"regen_{idx}", icon=":material/refresh:", help="Regenerate", width="content"):
                        st.session_state.regenerate_idx = idx
                        st.rerun()
                    if st.button(
                        "",
                        key=f"up_{idx}",
                        icon=":material/thumb_up:",
                        type="primary" if fb == "up" else "secondary",
                        help="Good response",
                        width="content",
                    ):
                        st.session_state.feedback[idx] = None if fb == "up" else "up"
                        st.rerun()
                    if st.button(
                        "",
                        key=f"down_{idx}",
                        icon=":material/thumb_down:",
                        type="primary" if fb == "down" else "secondary",
                        help="Bad response",
                        width="content",
                    ):
                        st.session_state.feedback[idx] = None if fb == "down" else "down"
                        st.rerun()

    if st.session_state.pending_prompt:
        prompt_text = st.session_state.pending_prompt
        pending_imgs = list(st.session_state.pending_images)
        st.session_state.pending_prompt = None
        st.session_state.pending_images = []
        if not api_key:
            st.error("Add your Groq API key in Settings (sidebar) to continue.")
        else:
            with st.chat_message("user"):
                if pending_imgs:
                    render_user_images(pending_imgs)
                st.markdown(prompt_text)
            answer, hits, images = generate_reply(
                prompt_text,
                api_key,
                model_id,
                temperature,
                index,
                has_docs,
                attached_user_images=pending_imgs,
                available_models=models,
            )
            remember_session_images(pending_imgs)
            user_msg = {"role": "user", "content": prompt_text}
            if pending_imgs:
                user_msg["user_images"] = pending_imgs
            st.session_state.messages.append(user_msg)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": hits, "images": images}
            )
            save_current_session()
            st.rerun()

    composer_val = st.chat_input(
        "Ask anything",
        accept_file="multiple",
        file_type=ALL_UPLOAD_EXTS,
        key="main_chat_input",
    )

if composer_val:
    attached_files = getattr(composer_val, "files", None) or []
    prompt_text = (getattr(composer_val, "text", None) or "").strip()
    added_docs, attached_imgs = split_and_ingest_chat_files(attached_files)

    if attached_imgs and not prompt_text:
        prompt_text = "Describe this image and extract any visible text."

    if prompt_text:
        if not api_key:
            st.error("Add your Groq API key in Settings (sidebar) to continue.")
        else:
            st.session_state.pending_images = attached_imgs
            st.session_state.pending_prompt = prompt_text
            st.rerun()
    elif added_docs:
        st.rerun()
