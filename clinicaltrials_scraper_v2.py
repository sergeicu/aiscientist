#!/usr/bin/env python3
"""
ClinicalTrials.gov Scraper for Boston Children's Hospital (v2)

This version uses multiple methods to query ClinicalTrials.gov:
1. pytrials library (Python wrapper)
2. Direct API v2 calls (fallback)
3. CSV download option (manual fallback)
"""

import json
import csv
import time
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
import sys

try:
    from pytrials.client import ClinicalTrials
    HAS_PYTRIALS = True
except ImportError:
    HAS_PYTRIALS = False
    print("Warning: pytrials not available. Install with: pip install pytrials")


class ClinicalTrialsScraperV2:
    """Enhanced scraper with multiple query methods."""

    def __init__(self, organization: str = "Boston Children's Hospital"):
        """
        Initialize the scraper.

        Args:
            organization: Name of the organization to search for
        """
        self.organization = organization
        if HAS_PYTRIALS:
            self.ct_client = ClinicalTrials()
        else:
            self.ct_client = None
            print("Warning: pytrials client not initialized")

    def search_with_pytrials(self, max_studies: int = 1000) -> List[Dict[str, Any]]:
        """
        Search using pytrials library.

        Args:
            max_studies: Maximum number of studies to retrieve

        Returns:
            List of study records
        """
        if not self.ct_client:
            raise RuntimeError("pytrials not available")

        print(f"Searching ClinicalTrials.gov for: {self.organization}")
        print(f"Maximum studies to retrieve: {max_studies}")

        # Search using multiple query types
        all_studies = []

        # Method 1: Search by organization/sponsor
        print("\n[1/3] Searching by sponsor/collaborator...")
        try:
            # Note: pytrials uses the classic API which might have different availability
            studies = self.ct_client.get_full_studies(
                search_expr=f'"{self.organization}"',
                max_studies=max_studies
            )

            for study in studies:
                all_studies.append(study)
                if len(all_studies) % 100 == 0:
                    print(f"  Retrieved {len(all_studies)} studies...")

            print(f"  Found {len(studies)} studies")

        except Exception as e:
            print(f"  Error: {e}")

        # Method 2: Search by location
        print("\n[2/3] Searching by location...")
        try:
            location_studies = self.ct_client.get_full_studies(
                search_expr='AREA[LocationFacility]"Boston Children\'s Hospital"',
                max_studies=max_studies
            )

            # Deduplicate based on NCT ID
            existing_ncts = {self._extract_nct_id(s) for s in all_studies}

            for study in location_studies:
                nct_id = self._extract_nct_id(study)
                if nct_id not in existing_ncts:
                    all_studies.append(study)
                    existing_ncts.add(nct_id)

                if len(all_studies) % 100 == 0:
                    print(f"  Total unique studies: {len(all_studies)}...")

            print(f"  Added {len(location_studies) - (len(all_studies) - len(existing_ncts))} new unique studies")

        except Exception as e:
            print(f"  Error: {e}")

        # Method 3: Get study fields we care about
        print(f"\n[3/3] Total studies found: {len(all_studies)}")

        return all_studies

    def _extract_nct_id(self, study: Dict[str, Any]) -> str:
        """Extract NCT ID from study record."""
        try:
            if 'ProtocolSection' in study:
                return study['ProtocolSection']['IdentificationModule']['NCTId']
            elif 'Rank' in study:
                # Classic API format
                id_info = study.get('Study', {}).get('ProtocolSection', {}).get('IdentificationModule', {})
                return id_info.get('NCTId', '')
        except (KeyError, TypeError):
            return ''
        return ''

    def flatten_study_pytrials(self, study: Dict[str, Any]) -> Dict[str, Any]:
        """
        Flatten pytrials study data.

        Args:
            study: Study data from pytrials

        Returns:
            Flattened dictionary
        """
        # pytrials returns data in different formats depending on the method used
        # Try to handle both formats

        # Check if this is wrapped in a Study key (classic API format)
        if 'Study' in study:
            study = study['Study']

        protocol = study.get('ProtocolSection', {})

        # Extract identification
        id_module = protocol.get('IdentificationModule', {})
        nct_id = id_module.get('NCTId', '')
        brief_title = id_module.get('BriefTitle', '')
        official_title = id_module.get('OfficialTitle', '')

        # Extract status
        status_module = protocol.get('StatusModule', {})
        overall_status = status_module.get('OverallStatus', '')
        start_date_struct = status_module.get('StartDateStruct', {})
        start_date = start_date_struct.get('StartDate', '')
        completion_date_struct = status_module.get('CompletionDateStruct', {})
        completion_date = completion_date_struct.get('CompletionDate', '')

        # Extract sponsor
        sponsor_module = protocol.get('SponsorCollaboratorsModule', {})
        lead_sponsor = sponsor_module.get('LeadSponsor', {}).get('Name', '')
        collaborators = sponsor_module.get('Collaborators', [])
        collaborator_names = '; '.join([c.get('Name', '') for c in collaborators])

        # Extract conditions
        conditions_module = protocol.get('ConditionsModule', {})
        conditions = '; '.join(conditions_module.get('ConditionList', {}).get('Condition', []))

        # Extract interventions
        interventions_module = protocol.get('ArmsInterventionsModule', {})
        interventions = interventions_module.get('InterventionList', {}).get('Intervention', [])
        intervention_list = '; '.join([
            f"{i.get('InterventionType', '')}: {i.get('InterventionName', '')}"
            for i in interventions
        ])

        # Extract design
        design_module = protocol.get('DesignModule', {})
        study_type = design_module.get('StudyType', '')
        phases = design_module.get('PhaseList', {}).get('Phase', [])
        phase = '; '.join(phases) if phases else 'N/A'

        # Extract enrollment
        enrollment_info = design_module.get('EnrollmentInfo', {})
        enrollment_count = enrollment_info.get('EnrollmentCount', '')
        enrollment_type = enrollment_info.get('EnrollmentType', '')

        # Extract description
        desc_module = protocol.get('DescriptionModule', {})
        brief_summary = desc_module.get('BriefSummary', '')
        detailed_desc = desc_module.get('DetailedDescription', '')

        # Extract locations
        locations_module = protocol.get('ContactsLocationsModule', {})
        locations = locations_module.get('LocationList', {}).get('Location', [])
        location_facilities = '; '.join([loc.get('LocationFacility', '') for loc in locations])
        location_cities = '; '.join(set([loc.get('LocationCity', '') for loc in locations if loc.get('LocationCity')]))
        location_states = '; '.join(set([loc.get('LocationState', '') for loc in locations if loc.get('LocationState')]))

        # Extract eligibility
        eligibility_module = protocol.get('EligibilityModule', {})
        gender = eligibility_module.get('Gender', '')
        min_age = eligibility_module.get('MinimumAge', '')
        max_age = eligibility_module.get('MaximumAge', '')

        # Derive year
        year = ''
        if start_date:
            try:
                # Parse date (format: "Month Year" or "Month Day, Year")
                parts = start_date.split()
                year = parts[-1] if parts else ''
            except:
                pass

        return {
            'NCT_ID': nct_id,
            'Brief_Title': brief_title,
            'Official_Title': official_title,
            'Overall_Status': overall_status,
            'Study_Type': study_type,
            'Phase': phase,
            'Conditions': conditions,
            'Interventions': intervention_list,
            'Enrollment_Count': enrollment_count,
            'Enrollment_Type': enrollment_type,
            'Start_Date': start_date,
            'Completion_Date': completion_date,
            'Year': year,
            'Lead_Sponsor': lead_sponsor,
            'Collaborators': collaborator_names,
            'Location_Facilities': location_facilities,
            'Location_Cities': location_cities,
            'Location_States': location_states,
            'Brief_Summary': brief_summary,
            'Detailed_Description': detailed_desc,
            'Gender': gender,
            'Minimum_Age': min_age,
            'Maximum_Age': max_age,
        }

    def save_to_csv(self, studies: List[Dict[str, Any]], output_path: Path) -> None:
        """Save studies to CSV."""
        if not studies:
            print("Warning: No studies to save")
            return

        # Flatten all studies
        print(f"Flattening {len(studies)} study records...")
        flattened_studies = []
        for study in studies:
            try:
                flattened = self.flatten_study_pytrials(study)
                flattened_studies.append(flattened)
            except Exception as e:
                print(f"Error flattening study: {e}")
                continue

        if not flattened_studies:
            print("Error: No studies could be flattened")
            return

        # Write to CSV
        print(f"Saving {len(flattened_studies)} studies to {output_path}")

        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=flattened_studies[0].keys())
            writer.writeheader()
            writer.writerows(flattened_studies)

        print(f"✓ Successfully saved to {output_path}")

    def save_to_json(self, studies: List[Dict[str, Any]], output_path: Path) -> None:
        """Save raw studies to JSON."""
        print(f"Saving {len(studies)} studies to {output_path}")

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(studies, f, indent=2, ensure_ascii=False)

        print(f"✓ Successfully saved to {output_path}")


def main():
    """Main function."""
    if not HAS_PYTRIALS:
        print("Error: pytrials library is required")
        print("Install with: pip install pytrials")
        sys.exit(1)

    # Create output directory
    output_dir = Path("data/clinicaltrials")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize scraper
    print("=" * 60)
    print("ClinicalTrials.gov Scraper for Boston Children's Hospital")
    print("=" * 60)
    scraper = ClinicalTrialsScraperV2("Boston Children's Hospital")

    # Search for studies
    try:
        studies = scraper.search_with_pytrials(max_studies=2000)
    except Exception as e:
        print(f"\nError during search: {e}")
        print("\nNote: If you're getting 403 errors, the API may be blocked in this environment.")
        print("Alternative: Download data manually from:")
        print("  https://clinicaltrials.gov/search?term=Boston+Children%27s+Hospital")
        sys.exit(1)

    if not studies:
        print("\nNo studies found.")
        sys.exit(1)

    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Save to CSV
    csv_path = output_dir / f"bch_clinical_trials_{timestamp}.csv"
    scraper.save_to_csv(studies, csv_path)

    # Save to JSON (raw data)
    json_path = output_dir / f"bch_clinical_trials_{timestamp}.json"
    scraper.save_to_json(studies, json_path)

    print("\n" + "=" * 60)
    print("✓ Scraping complete!")
    print(f"  Total studies: {len(studies)}")
    print(f"  CSV: {csv_path}")
    print(f"  JSON: {json_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
