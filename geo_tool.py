# geo_tool.py
import os
import ipinfo
from langchain.tools import tool

# Global cache for location
_cached_location = None

@tool
def get_user_location() -> str:
    """Get the user's approximate city and region based on their IP address. Use this to find out where the user is before checking weather."""
    global _cached_location
    
    # 1. Check if we already have the location
    if _cached_location:
        return _cached_location
        
    try:
        token = os.getenv("IPINFO_TOKEN")
        handler = ipinfo.getHandler(access_token=token) if token else ipinfo.getHandler()
        details = handler.getDetails()

        city = details.city if details.city else "Unknown City"
        region = details.region if details.region else "Unknown Region"

        _cached_location = f"User is located in {city}, {region}."
        return _cached_location
    except Exception:
        return "Could not determine user location automatically."