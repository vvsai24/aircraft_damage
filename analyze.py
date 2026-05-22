import os
from enum import Enum

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from detector import Detection
