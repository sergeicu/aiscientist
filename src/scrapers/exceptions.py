"""Custom exceptions for scrapers module."""


class APIError(Exception):
    """Base exception for API errors."""
    pass


class PubMedAPIError(APIError):
    """Base exception for PubMed API errors."""
    pass


class NetworkError(APIError):
    """Raised when network request fails."""
    pass


class RateLimitError(PubMedAPIError):
    """Raised when rate limit is exceeded."""
    pass


class ParseError(APIError):
    """Raised when response/XML parsing fails."""
    pass
