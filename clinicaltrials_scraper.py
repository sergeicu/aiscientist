#!/usr/bin/env python3
"""
ClinicalTrials.gov Scraper for Boston Children's Hospital

This script queries the ClinicalTrials.gov API v2 to retrieve all studies
associated with Boston Children's Hospital.
"""

import requests
import json
import csv
import time
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
from loguru import logger


class ClinicalTrialsScraper:
    """Scraper for ClinicalTrials.gov API v2."""

    BASE_URL = "https://clinicaltrials.gov/api/v2"

    # Fields to retrieve from the API
    # These are the most relevant fields for research analysis
    FIELDS = [
        "NCTId",                          # Unique trial identifier
        "BriefTitle",                     # Short title
        "OfficialTitle",                  # Full official title
        "OverallStatus",                  # Current status (Recruiting, Completed, etc.)
        "StudyType",                      # Interventional, Observational, etc.
        "Phase",                          # Phase 1, 2, 3, 4, N/A
        "Condition",                      # Medical conditions studied
        "Intervention",                   # Interventions/treatments
        "PrimaryOutcomeMeasure",          # Primary outcome measures
        "SecondaryOutcomeMeasure",        # Secondary outcome measures
        "EnrollmentCount",                # Number of participants
        "EnrollmentType",                 # Actual or Anticipated
        "StartDate",                      # Study start date
        "PrimaryCompletionDate",          # Primary completion date
        "CompletionDate",                 # Overall completion date
        "StudyFirstPostDate",             # Date first posted
        "LastUpdatePostDate",             # Date last updated
        "LeadSponsorName",                # Primary sponsor
        "CollaboratorName",               # Collaborating organizations
        "LocationFacility",               # Study locations
        "LocationCity",                   # Cities
        "LocationState",                  # States
        "LocationCountry",                # Countries
        "BriefSummary",                   # Study summary
        "DetailedDescription",            # Detailed description
        "DesignAllocation",               # Randomized, Non-randomized, etc.
        "DesignInterventionModel",        # Parallel, Crossover, etc.
        "DesignPrimaryPurpose",           # Treatment, Prevention, etc.
        "DesignMasking",                  # Blinding information
        "EligibilityCriteria",            # Inclusion/exclusion criteria
        "Gender",                         # Gender eligibility
        "MinimumAge",                     # Minimum age
        "MaximumAge",                     # Maximum age
        "HealthyVolunteers",              # Accepts healthy volunteers
        "CentralContactName",             # Contact information
        "CentralContactPhone",
        "CentralContactEMail",
        "ResponsiblePartyType",           # Who is responsible
        "HasExpandedAccess",              # Expanded access available
    ]

    def __init__(self, organization: str = "Boston Children's Hospital"):
        """
        Initialize the scraper.

        Args:
            organization: Name of the organization to search for
        """
        self.organization = organization
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Research-Scraper/1.0 (Academic Research)'
        })

    def search_studies(
        self,
        page_size: int = 100,
        max_pages: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for all studies associated with the organization.

        Args:
            page_size: Number of results per page (max 100)
            max_pages: Maximum number of pages to retrieve (None = all)

        Returns:
            List of study records
        """
        all_studies = []
        page_token = None
        page_count = 0

        logger.info(f"Searching for studies associated with: {self.organization}")

        while True:
            # Check max pages limit
            if max_pages and page_count >= max_pages:
                logger.info(f"Reached maximum page limit: {max_pages}")
                break

            # Make API request
            # Note: Not specifying fields parameter returns all available fields
            params = {
                "query.term": self.organization,
                "pageSize": page_size,
                "format": "json"
            }

            if page_token:
                params["pageToken"] = page_token

            try:
                logger.debug(f"Fetching page {page_count + 1}...")
                response = self.session.get(
                    f"{self.BASE_URL}/studies",
                    params=params,
                    timeout=30
                )
                response.raise_for_status()

                data = response.json()

                # Extract studies
                studies = data.get("studies", [])
                all_studies.extend(studies)

                page_count += 1
                logger.info(
                    f"Page {page_count}: Retrieved {len(studies)} studies "
                    f"(Total: {len(all_studies)})"
                )

                # Check if there are more pages
                page_token = data.get("nextPageToken")
                if not page_token:
                    logger.info("No more pages available")
                    break

                # Be nice to the API
                time.sleep(0.5)

            except requests.exceptions.RequestException as e:
                logger.error(f"API request failed: {e}")
                raise

        logger.info(f"Total studies retrieved: {len(all_studies)}")
        return all_studies

    def flatten_study(self, study: Dict[str, Any]) -> Dict[str, Any]:
        """
        Flatten nested study data into a single-level dictionary.

        Args:
            study: Nested study data from API

        Returns:
            Flattened dictionary suitable for CSV export
        """
        protocol = study.get("protocolSection", {})

        # Extract identification
        id_module = protocol.get("identificationModule", {})
        nct_id = id_module.get("nctId", "")
        brief_title = id_module.get("briefTitle", "")
        official_title = id_module.get("officialTitle", "")

        # Extract status
        status_module = protocol.get("statusModule", {})
        overall_status = status_module.get("overallStatus", "")
        start_date = self._extract_date(status_module.get("startDateStruct"))
        completion_date = self._extract_date(status_module.get("completionDateStruct"))
        primary_completion = self._extract_date(status_module.get("primaryCompletionDateStruct"))
        study_first_post = self._extract_date(status_module.get("studyFirstPostDateStruct"))
        last_update_post = self._extract_date(status_module.get("lastUpdatePostDateStruct"))

        # Extract sponsor/collaborators
        sponsor_module = protocol.get("sponsorCollaboratorsModule", {})
        lead_sponsor = sponsor_module.get("leadSponsor", {}).get("name", "")
        collaborators = sponsor_module.get("collaborators", [])
        collaborator_names = "; ".join([c.get("name", "") for c in collaborators])

        # Extract description
        desc_module = protocol.get("descriptionModule", {})
        brief_summary = desc_module.get("briefSummary", "")
        detailed_desc = desc_module.get("detailedDescription", "")

        # Extract conditions
        conditions_module = protocol.get("conditionsModule", {})
        conditions = "; ".join(conditions_module.get("conditions", []))

        # Extract interventions
        interventions_module = protocol.get("armsInterventionsModule", {})
        interventions = interventions_module.get("interventions", [])
        intervention_list = "; ".join([
            f"{i.get('type', '')}: {i.get('name', '')}"
            for i in interventions
        ])

        # Extract outcomes
        outcomes_module = protocol.get("outcomesModule", {})
        primary_outcomes = outcomes_module.get("primaryOutcomes", [])
        secondary_outcomes = outcomes_module.get("secondaryOutcomes", [])
        primary_outcome_text = "; ".join([o.get("measure", "") for o in primary_outcomes])
        secondary_outcome_text = "; ".join([o.get("measure", "") for o in secondary_outcomes])

        # Extract eligibility
        eligibility_module = protocol.get("eligibilityModule", {})
        gender = eligibility_module.get("sex", "")
        min_age = eligibility_module.get("minimumAge", "")
        max_age = eligibility_module.get("maximumAge", "")
        healthy_volunteers = eligibility_module.get("healthyVolunteers", "")
        eligibility_criteria = eligibility_module.get("eligibilityCriteria", "")

        # Extract design
        design_module = protocol.get("designModule", {})
        study_type = design_module.get("studyType", "")
        phases = design_module.get("phases", [])
        phase = "; ".join(phases) if phases else "N/A"

        design_info = design_module.get("designInfo", {})
        allocation = design_info.get("allocation", "")
        intervention_model = design_info.get("interventionModel", "")
        primary_purpose = design_info.get("primaryPurpose", "")
        masking = design_info.get("maskingInfo", {}).get("masking", "")

        enrollment_info = design_module.get("enrollmentInfo", {})
        enrollment_count = enrollment_info.get("count", "")
        enrollment_type = enrollment_info.get("type", "")

        # Extract locations
        locations_module = protocol.get("contactsLocationsModule", {})
        locations = locations_module.get("locations", [])
        location_facilities = "; ".join([loc.get("facility", "") for loc in locations])
        location_cities = "; ".join(set([loc.get("city", "") for loc in locations if loc.get("city")]))
        location_states = "; ".join(set([loc.get("state", "") for loc in locations if loc.get("state")]))
        location_countries = "; ".join(set([loc.get("country", "") for loc in locations if loc.get("country")]))

        # Extract contacts
        central_contacts = locations_module.get("centralContacts", [])
        contact_info = ""
        if central_contacts:
            contact = central_contacts[0]
            contact_info = f"{contact.get('name', '')} | {contact.get('phone', '')} | {contact.get('email', '')}"

        # Return flattened data
        return {
            "NCT_ID": nct_id,
            "Brief_Title": brief_title,
            "Official_Title": official_title,
            "Overall_Status": overall_status,
            "Study_Type": study_type,
            "Phase": phase,
            "Conditions": conditions,
            "Interventions": intervention_list,
            "Primary_Outcomes": primary_outcome_text,
            "Secondary_Outcomes": secondary_outcome_text,
            "Enrollment_Count": enrollment_count,
            "Enrollment_Type": enrollment_type,
            "Start_Date": start_date,
            "Primary_Completion_Date": primary_completion,
            "Completion_Date": completion_date,
            "Study_First_Posted": study_first_post,
            "Last_Update_Posted": last_update_post,
            "Lead_Sponsor": lead_sponsor,
            "Collaborators": collaborator_names,
            "Location_Facilities": location_facilities,
            "Location_Cities": location_cities,
            "Location_States": location_states,
            "Location_Countries": location_countries,
            "Brief_Summary": brief_summary,
            "Detailed_Description": detailed_desc,
            "Design_Allocation": allocation,
            "Design_Intervention_Model": intervention_model,
            "Design_Primary_Purpose": primary_purpose,
            "Design_Masking": masking,
            "Eligibility_Criteria": eligibility_criteria,
            "Gender": gender,
            "Minimum_Age": min_age,
            "Maximum_Age": max_age,
            "Healthy_Volunteers": healthy_volunteers,
            "Central_Contact": contact_info,
        }

    def _extract_date(self, date_struct: Optional[Dict[str, Any]]) -> str:
        """Extract date from API date structure."""
        if not date_struct:
            return ""
        return date_struct.get("date", "")

    def save_to_csv(self, studies: List[Dict[str, Any]], output_path: Path) -> None:
        """
        Save studies to CSV file.

        Args:
            studies: List of study records
            output_path: Path to output CSV file
        """
        if not studies:
            logger.warning("No studies to save")
            return

        # Flatten all studies
        flattened_studies = [self.flatten_study(s) for s in studies]

        # Write to CSV
        logger.info(f"Saving {len(flattened_studies)} studies to {output_path}")

        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=flattened_studies[0].keys())
            writer.writeheader()
            writer.writerows(flattened_studies)

        logger.info(f"Successfully saved to {output_path}")

    def save_to_json(self, studies: List[Dict[str, Any]], output_path: Path) -> None:
        """
        Save raw studies to JSON file.

        Args:
            studies: List of study records
            output_path: Path to output JSON file
        """
        logger.info(f"Saving {len(studies)} studies to {output_path}")

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(studies, f, indent=2, ensure_ascii=False)

        logger.info(f"Successfully saved to {output_path}")


def main():
    """Main function to run the scraper."""
    import sys

    # Setup logging
    logger.remove()
    logger.add(
        sys.stderr,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
        level="INFO",
        colorize=True
    )

    # Create output directory
    output_dir = Path("data/clinicaltrials")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize scraper
    scraper = ClinicalTrialsScraper("Boston Children's Hospital")

    # Search for studies
    logger.info("Starting ClinicalTrials.gov scraper...")
    studies = scraper.search_studies(page_size=100)

    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Save to CSV
    csv_path = output_dir / f"bch_clinical_trials_{timestamp}.csv"
    scraper.save_to_csv(studies, csv_path)

    # Save to JSON (raw data)
    json_path = output_dir / f"bch_clinical_trials_{timestamp}.json"
    scraper.save_to_json(studies, json_path)

    logger.info("Scraping complete!")
    logger.info(f"CSV: {csv_path}")
    logger.info(f"JSON: {json_path}")


if __name__ == "__main__":
    main()
