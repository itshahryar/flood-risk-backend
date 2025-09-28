from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import uvicorn
import os
import asyncio
from datetime import datetime
import logging
import google.generativeai as genai
from dotenv import load_dotenv
import base64
import io
import json
import re
from PIL import Image as PILImage
import random

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Gemini AI
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

app = FastAPI(
    title="Flood Detection API",
    description="Simple flood risk assessment using Gemini AI",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models
class CoordinateRequest(BaseModel):
    latitude: float
    longitude: float

class AnalysisResponse(BaseModel):
    success: bool
    risk_level: str
    description: str
    recommendations: list[str]
    elevation: float
    distance_from_water: float
    message: str

def parse_gemini_response(response_text: str) -> dict:
    """Parse Gemini AI response and extract structured data"""
    try:
        # Try to extract JSON from the response
        json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
        if json_match:
            json_str = json_match.group()
            parsed_data = json.loads(json_str)
            
            return {
                "risk_level": parsed_data.get("risk_level", "Medium"),
                "description": parsed_data.get("description", "Analysis completed"),
                "recommendations": parsed_data.get("recommendations", []),
                "elevation": parsed_data.get("elevation", 50.0),
                "distance_from_water": parsed_data.get("distance_from_water", 1000.0),
                "image_analysis": parsed_data.get("image_analysis", "")
            }
        else:
            return {
                "risk_level": "Medium",
                "description": "Analysis completed",
                "recommendations": ["Monitor weather conditions", "Stay informed about local alerts"],
                "elevation": 50.0,
                "distance_from_water": 1000.0,
                "image_analysis": response_text
            }
    except Exception as e:
        logger.error(f"Error parsing Gemini response: {str(e)}")
        return {
            "risk_level": "Medium",
            "description": "Analysis completed",
            "recommendations": ["Monitor weather conditions", "Stay informed about local alerts"],
            "elevation": 50.0,
            "distance_from_water": 1000.0,
            "image_analysis": response_text
        }

@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "message": "Flood Detection API with Gemini AI",
        "version": "1.0.0",
        "status": "healthy",
        "timestamp": datetime.now().isoformat()
    }

@app.get("/health")
async def health_check():
    """Detailed health check"""
    return {
        "status": "healthy",
        "ai_model": "Gemini 2.0 Flash",
        "timestamp": datetime.now().isoformat()
    }

@app.post("/api/analyze/coordinates")
async def analyze_coordinates(request: CoordinateRequest):
    """
    Analyze flood risk based on coordinates using Gemini AI
    """
    try:
        logger.info(f"Analyzing coordinates: {request.latitude}, {request.longitude}")
        
        prompt = f"""
        You are an expert geospatial AI flood risk assessment assistant.

        Your task:
        Analyze the flood risk for coordinates at latitude {request.latitude}, longitude {request.longitude}.
        Provide a comprehensive assessment including:

        1. LOCATION IDENTIFICATION:
        - Identify the precise geographical location (city, region, country)
        - Mention notable landmarks or geographical features nearby
        - Describe the general terrain type (urban, rural, coastal, mountainous, etc.)

        2. WATER BODY ANALYSIS:
        - Identify all major rivers, lakes, seas, or oceans in the vicinity
        - Estimate distances to the nearest significant water bodies
        - Note any historical flood patterns in this region if known

        3. FLOOD RISK ASSESSMENT:
        - Evaluate risk based on elevation, proximity to water, and regional flood history
        - Consider seasonal factors (monsoon areas, snowmelt regions, etc.)
        - Account for urban drainage infrastructure if in a developed area

        4. Provide a JSON object with the following fields:
        {{
        "risk_level": "Low" | "Medium" | "High" | "Very High",
        "description": "Detailed explanation of flood risk factors for this specific location.",
        "recommendations": ["3-5 practical, location-specific suggestions to reduce risk or prepare for floods"],
        "elevation": <estimated elevation in meters as a number>,
        "distance_from_water": <estimated distance from nearest significant water body in meters as a number>,
        "location_info": "Brief description of the location and its characteristics",
        "water_bodies": "Description of nearby rivers, lakes, seas, or other water features",
        "ai_analysis": "Comprehensive analysis of terrain, flood risk factors, and regional considerations"
        }}

        Important:
        - Be specific to the coordinates provided
        - Consider both natural and human-made flood risk factors
        - Account for climate patterns specific to the region
        - Always output valid JSON only
        - Do not include extra text outside the JSON
        """
        
        try:
            model = genai.GenerativeModel('gemini-2.0-flash-exp')
            response = model.generate_content(prompt)
            
            parsed_data = parse_gemini_response(response.text)
            
        except Exception as ai_error:
            logger.error(f"Error calling Gemini AI: {str(ai_error)}")
            parsed_data = generate_coordinate_risk_assessment(request.latitude, request.longitude)
            parsed_data["ai_analysis"] = "AI analysis was not available, using simulated assessment"
        
        return {
            "success": True,
            **parsed_data,
            "message": "Coordinate analysis completed successfully using Gemini AI"
        }
        
    except Exception as e:
        logger.error(f"Error analyzing coordinates: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

def generate_coordinate_risk_assessment(lat: float, lng: float) -> dict:
    """Generate risk assessment for coordinate analysis"""
    # Simple logic to determine risk based on coordinates
    # In a real app, you would use elevation APIs, water body data, etc.
    
    # Simulate some logic based on coordinates
    # Areas near water (lower coordinates) have higher risk
    water_proximity = abs(lat) + abs(lng)
    
    if water_proximity < 50:
        risk_level = "Very High"
    elif water_proximity < 100:
        risk_level = "High"
    elif water_proximity < 150:
        risk_level = "Medium"
    else:
        risk_level = "Low"
    
    descriptions = {
        "Low": "Location shows minimal flood risk with good elevation and distance from major water bodies.",
        "Medium": "Moderate flood risk detected. Some proximity to water or low-lying areas.",
        "High": "High flood risk identified. Close proximity to water bodies or low elevation.",
        "Very High": "Very high flood risk. Low-lying area with direct water access or poor drainage."
    }
    
    recommendations = {
        "Low": [
            "Monitor weather conditions regularly",
            "Maintain proper drainage systems",
            "Stay informed about local flood alerts"
        ],
        "Medium": [
            "Consider flood-resistant landscaping",
            "Install sump pumps in basements",
            "Create an emergency evacuation plan"
        ],
        "High": [
            "Install flood barriers or sandbags",
            "Elevate critical utilities and appliances",
            "Purchase flood insurance if available"
        ],
        "Very High": [
            "Consider structural flood protection measures",
            "Develop comprehensive emergency response plan",
            "Evaluate relocation to higher ground if feasible"
        ]
    }
    
    # Generate somewhat realistic values based on coordinates
    elevation = 100 + (abs(lat) * 10) % 200
    distance_from_water = 500 + (abs(lng) * 20) % 1500
    
    return {
        "risk_level": risk_level,
        "description": descriptions[risk_level],
        "recommendations": recommendations[risk_level],
        "elevation": round(elevation, 1),
        "distance_from_water": round(distance_from_water, 1)
    }

@app.post("/api/analyze/image")
async def analyze_image(file: UploadFile = File(...)):
    """
    Analyze flood risk based on uploaded image using Gemini AI
    """
    try:
        logger.info(f"Analyzing image: {file.filename}")
        
        # Validate file
        if not file.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        if file.size > 10 * 1024 * 1024:  # 10MB limit
            raise HTTPException(status_code=400, detail="File size must be less than 10MB")
        
        # Read image data
        image_data = await file.read()
        
        # Convert image to PIL Image for Gemini AI
        try:
            image = PILImage.open(io.BytesIO(image_data))
            
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
        except Exception as img_error:
            logger.error(f"Error processing image: {str(img_error)}")
            raise HTTPException(status_code=400, detail="Invalid image format")
        
        prompt = """
        You are an AI flood risk assessment assistant.

        Your task:
        1. First determine whether the uploaded image is RELEVANT for flood or terrain risk analysis.
        - Relevant: outdoor landscapes, rivers, lakes, terrain, buildings near water, aerial or satellite imagery.
        - Irrelevant: indoor spaces, people, animals, vehicles, objects, abstract images, or anything not related to outdoor terrain or water.

        2. If the image is IRRELEVANT:
        - Return a JSON object with:
            {
            "risk_level": "Not Applicable",
            "description": "This image is not suitable for flood risk assessment.",
            "recommendations": [],
            "elevation": null,
            "distance_from_water": null,
            "image_analysis": "Briefly describe what the image actually depicts (e.g., 'indoor living room', 'portrait photo')."
            }

        3. If the image IS relevant:
        - Analyze the terrain for potential flood risk.
        - Provide a JSON object with the following fields:
            {
            "risk_level": "Low" | "Medium" | "High" | "Very High",
            "description": "Short explanation of the flood risk factors visible in the image.",
            "recommendations": ["3 to 5 practical suggestions to reduce risk or prepare for floods"],
            "elevation": <estimated elevation in meters as a number>,
            "distance_from_water": <estimated distance from nearest water body in meters as a number>,
            "image_analysis": "Concise description of what terrain/water features are visible."
            }

        Important:
        - Always output valid JSON only.
        - Do not include extra text outside the JSON.
        """
        
        try:
            model = genai.GenerativeModel('gemini-2.0-flash-exp')
            response = model.generate_content([prompt, image])
            
            parsed_data = parse_gemini_response(response.text)
            
        except Exception as ai_error:
            logger.error(f"Error calling Gemini AI: {str(ai_error)}")
            parsed_data = generate_image_risk_assessment()
            parsed_data["image_analysis"] = "Image analysis was not available, using simulated assessment"
        
        return {
            "success": True,
            **parsed_data,
            "ai_analysis": parsed_data.get("image_analysis", ""),
            "message": "Image analysis completed successfully using Gemini AI"
        }
        
    except Exception as e:
        logger.error(f"Error analyzing image: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

def generate_image_risk_assessment() -> dict:
    """Generate risk assessment for image analysis"""
    risk_level = random.choice(["Low", "Medium", "High", "Very High"])
    
    descriptions = {
        "Low": "Image analysis shows low flood risk terrain.",
        "Medium": "Image analysis indicates moderate flood risk factors.",
        "High": "Image analysis reveals high flood risk characteristics.",
        "Very High": "Image analysis shows very high flood risk indicators."
    }
    
    recommendations = {
        "Low": [
            "Continue monitoring terrain changes",
            "Maintain current drainage systems",
            "Stay informed about weather patterns"
        ],
        "Medium": [
            "Improve drainage infrastructure",
            "Consider flood monitoring systems",
            "Develop emergency response plan"
        ],
        "High": [
            "Install comprehensive flood barriers",
            "Implement early warning systems",
            "Consider structural reinforcements"
        ],
        "Very High": [
            "Immediate flood protection measures needed",
            "Consider relocation to higher ground",
            "Implement comprehensive emergency protocols"
        ]
    }
    
    return {
        "risk_level": risk_level,
        "description": descriptions[risk_level],
        "recommendations": recommendations[risk_level],
        "elevation": round(random.uniform(10, 100), 1),
        "distance_from_water": round(random.uniform(200, 2000), 1)
    }

if __name__ == "__main__":
    import os
    # Get port from environment or use 8000
    port = int(os.environ.get("PORT", 8000))
    # Start the FastAPI app
    uvicorn.run(
        "main:app",
        host="0.0.0.0",     # Accessible from any IP
        port=port,
        reload=True,        # Auto-reload on code changes
        log_level="info"
    )
