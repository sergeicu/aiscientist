#!/usr/bin/env python3
"""
ClinicalTrials.gov API Demo

This script demonstrates the expected data structure and creates sample data
to show what the scraper would produce.
"""

import json
import csv
from pathlib import Path
from datetime import datetime

# Sample data representing what we'd get from ClinicalTrials.gov
SAMPLE_STUDIES = [
    {
        "protocolSection": {
            "identificationModule": {
                "nctId": "NCT12345678",
                "briefTitle": "Immunotherapy for Pediatric Leukemia",
                "officialTitle": "A Phase 2 Study of CAR-T Cell Therapy in Pediatric Acute Lymphoblastic Leukemia"
            },
            "statusModule": {
                "overallStatus": "RECRUITING",
                "startDateStruct": {"date": "2024-01-15"},
                "completionDateStruct": {"date": "2026-12-31"},
                "primaryCompletionDateStruct": {"date": "2026-06-30"}
            },
            "sponsorCollaboratorsModule": {
                "leadSponsor": {"name": "Boston Children's Hospital"},
                "collaborators": [
                    {"name": "Dana-Farber Cancer Institute"},
                    {"name": "National Cancer Institute"}
                ]
            },
            "descriptionModule": {
                "briefSummary": "This study evaluates CAR-T cell therapy in children with relapsed/refractory ALL.",
                "detailedDescription": "Detailed protocol description would go here..."
            },
            "conditionsModule": {
                "conditions": ["Acute Lymphoblastic Leukemia", "Pediatric Cancer"]
            },
            "armsInterventionsModule": {
                "interventions": [
                    {
                        "type": "Biological",
                        "name": "CAR-T Cell Therapy"
                    }
                ]
            },
            "outcomesModule": {
                "primaryOutcomes": [
                    {"measure": "Complete Remission Rate"}
                ],
                "secondaryOutcomes": [
                    {"measure": "Overall Survival"},
                    {"measure": "Progression-Free Survival"}
                ]
            },
            "eligibilityModule": {
                "sex": "ALL",
                "minimumAge": "1 Year",
                "maximumAge": "21 Years",
                "eligibilityCriteria": "Inclusion: Relapsed/refractory ALL, Age 1-21..."
            },
            "designModule": {
                "studyType": "INTERVENTIONAL",
                "phases": ["PHASE2"],
                "designInfo": {
                    "allocation": "N/A",
                    "interventionModel": "SINGLE_GROUP",
                    "primaryPurpose": "TREATMENT",
                    "maskingInfo": {"masking": "NONE"}
                },
                "enrollmentInfo": {
                    "count": 50,
                    "type": "ESTIMATED"
                }
            },
            "contactsLocationsModule": {
                "locations": [
                    {
                        "facility": "Boston Children's Hospital",
                        "city": "Boston",
                        "state": "Massachusetts",
                        "country": "United States"
                    }
                ]
            }
        }
    },
    {
        "protocolSection": {
            "identificationModule": {
                "nctId": "NCT87654321",
                "briefTitle": "Gene Therapy for Duchenne Muscular Dystrophy",
                "officialTitle": "Phase 1/2 Trial of AAV-Mediated Gene Transfer in Duchenne Muscular Dystrophy"
            },
            "statusModule": {
                "overallStatus": "ACTIVE_NOT_RECRUITING",
                "startDateStruct": {"date": "2022-03-01"},
                "completionDateStruct": {"date": "2025-06-30"},
                "primaryCompletionDateStruct": {"date": "2024-12-31"}
            },
            "sponsorCollaboratorsModule": {
                "leadSponsor": {"name": "Boston Children's Hospital"},
                "collaborators": [
                    {"name": "University of Florida"},
                    {"name": "National Institute of Neurological Disorders and Stroke"}
                ]
            },
            "descriptionModule": {
                "briefSummary": "This study evaluates gene therapy for Duchenne muscular dystrophy.",
                "detailedDescription": "AAV-mediated micro-dystrophin gene transfer..."
            },
            "conditionsModule": {
                "conditions": ["Duchenne Muscular Dystrophy", "Muscular Dystrophy"]
            },
            "armsInterventionsModule": {
                "interventions": [
                    {
                        "type": "Genetic",
                        "name": "AAV-Micro-Dystrophin"
                    }
                ]
            },
            "outcomesModule": {
                "primaryOutcomes": [
                    {"measure": "Safety and Tolerability"}
                ],
                "secondaryOutcomes": [
                    {"measure": "Muscle Dystrophin Expression"},
                    {"measure": "Motor Function"}
                ]
            },
            "eligibilityModule": {
                "sex": "MALE",
                "minimumAge": "4 Years",
                "maximumAge": "12 Years",
                "eligibilityCriteria": "Inclusion: DMD diagnosis, Age 4-12 years..."
            },
            "designModule": {
                "studyType": "INTERVENTIONAL",
                "phases": ["PHASE1", "PHASE2"],
                "designInfo": {
                    "allocation": "NON_RANDOMIZED",
                    "interventionModel": "SEQUENTIAL",
                    "primaryPurpose": "TREATMENT",
                    "maskingInfo": {"masking": "NONE"}
                },
                "enrollmentInfo": {
                    "count": 24,
                    "type": "ACTUAL"
                }
            },
            "contactsLocationsModule": {
                "locations": [
                    {
                        "facility": "Boston Children's Hospital",
                        "city": "Boston",
                        "state": "Massachusetts",
                        "country": "United States"
                    },
                    {
                        "facility": "University of Florida",
                        "city": "Gainesville",
                        "state": "Florida",
                        "country": "United States"
                    }
                ]
            }
        }
    },
    {
        "protocolSection": {
            "identificationModule": {
                "nctId": "NCT11223344",
                "briefTitle": "Observational Study of Rare Genetic Disorders",
                "officialTitle": "Natural History Study of Rare Genetic Disorders in Pediatric Patients"
            },
            "statusModule": {
                "overallStatus": "RECRUITING",
                "startDateStruct": {"date": "2023-06-01"},
                "completionDateStruct": {"date": "2028-06-01"},
                "primaryCompletionDateStruct": {"date": "2027-12-31"}
            },
            "sponsorCollaboratorsModule": {
                "leadSponsor": {"name": "Boston Children's Hospital"},
                "collaborators": []
            },
            "descriptionModule": {
                "briefSummary": "This observational study collects data on rare genetic disorders.",
                "detailedDescription": "Long-term follow-up of patients with rare genetic conditions..."
            },
            "conditionsModule": {
                "conditions": ["Rare Diseases", "Genetic Disorder"]
            },
            "armsInterventionsModule": {
                "interventions": []
            },
            "outcomesModule": {
                "primaryOutcomes": [
                    {"measure": "Disease Progression"},
                    {"measure": "Quality of Life"}
                ],
                "secondaryOutcomes": [
                    {"measure": "Biomarker Analysis"}
                ]
            },
            "eligibilityModule": {
                "sex": "ALL",
                "minimumAge": "0 Years",
                "maximumAge": "18 Years",
                "eligibilityCriteria": "Inclusion: Diagnosis of rare genetic disorder..."
            },
            "designModule": {
                "studyType": "OBSERVATIONAL",
                "phases": [],
                "designInfo": {
                    "observationalModel": "COHORT",
                    "timePerspective": "PROSPECTIVE"
                },
                "enrollmentInfo": {
                    "count": 500,
                    "type": "ESTIMATED"
                }
            },
            "contactsLocationsModule": {
                "locations": [
                    {
                        "facility": "Boston Children's Hospital",
                        "city": "Boston",
                        "state": "Massachusetts",
                        "country": "United States"
                    }
                ]
            }
        }
    }
]


def flatten_study(study: dict) -> dict:
    """Flatten study data for CSV export."""
    protocol = study.get("protocolSection", {})

    # Extract identification
    id_module = protocol.get("identificationModule", {})
    nct_id = id_module.get("nctId", "")
    brief_title = id_module.get("briefTitle", "")
    official_title = id_module.get("officialTitle", "")

    # Extract status
    status_module = protocol.get("statusModule", {})
    overall_status = status_module.get("overallStatus", "")
    start_date = status_module.get("startDateStruct", {}).get("date", "")
    completion_date = status_module.get("completionDateStruct", {}).get("date", "")
    primary_completion = status_module.get("primaryCompletionDateStruct", {}).get("date", "")

    # Extract sponsor
    sponsor_module = protocol.get("sponsorCollaboratorsModule", {})
    lead_sponsor = sponsor_module.get("leadSponsor", {}).get("name", "")
    collaborators = sponsor_module.get("collaborators", [])
    collaborator_names = "; ".join([c.get("name", "") for c in collaborators])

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
    eligibility_criteria = eligibility_module.get("eligibilityCriteria", "")

    # Extract design
    design_module = protocol.get("designModule", {})
    study_type = design_module.get("studyType", "")
    phases = design_module.get("phases", [])
    phase = "; ".join(phases) if phases else "N/A"

    design_info = design_module.get("designInfo", {})
    allocation = design_info.get("allocation", "")
    intervention_model = design_info.get("interventionModel", design_info.get("observationalModel", ""))
    primary_purpose = design_info.get("primaryPurpose", "")

    enrollment_info = design_module.get("enrollmentInfo", {})
    enrollment_count = enrollment_info.get("count", "")
    enrollment_type = enrollment_info.get("type", "")

    # Extract locations
    locations_module = protocol.get("contactsLocationsModule", {})
    locations = locations_module.get("locations", [])
    location_facilities = "; ".join([loc.get("facility", "") for loc in locations])
    location_cities = "; ".join(set([loc.get("city", "") for loc in locations if loc.get("city")]))
    location_states = "; ".join(set([loc.get("state", "") for loc in locations if loc.get("state")]))

    # Extract description
    desc_module = protocol.get("descriptionModule", {})
    brief_summary = desc_module.get("briefSummary", "")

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
        "Lead_Sponsor": lead_sponsor,
        "Collaborators": collaborator_names,
        "Location_Facilities": location_facilities,
        "Location_Cities": location_cities,
        "Location_States": location_states,
        "Design_Allocation": allocation,
        "Design_Model": intervention_model,
        "Design_Purpose": primary_purpose,
        "Brief_Summary": brief_summary,
        "Gender": gender,
        "Minimum_Age": min_age,
        "Maximum_Age": max_age,
        "Eligibility_Criteria": eligibility_criteria,
    }


def main():
    """Generate sample output files."""
    print("=" * 70)
    print("ClinicalTrials.gov Data Structure Demo")
    print("=" * 70)
    print()
    print("This demo shows the expected data structure and output format")
    print("for Boston Children's Hospital clinical trials data.")
    print()
    print(f"Sample studies: {len(SAMPLE_STUDIES)}")
    print()

    # Create output directory
    output_dir = Path("data/clinicaltrials")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save raw JSON
    json_path = output_dir / "bch_clinical_trials_SAMPLE.json"
    print(f"Saving sample JSON to: {json_path}")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({"studies": SAMPLE_STUDIES}, f, indent=2)

    # Flatten and save CSV
    flattened = [flatten_study(s) for s in SAMPLE_STUDIES]
    csv_path = output_dir / "bch_clinical_trials_SAMPLE.csv"
    print(f"Saving sample CSV to: {csv_path}")

    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=flattened[0].keys())
        writer.writeheader()
        writer.writerows(flattened)

    print()
    print("✓ Sample files created successfully!")
    print()
    print("=" * 70)
    print("Sample Study Details:")
    print("=" * 70)

    for study in flattened:
        print(f"\nNCT ID: {study['NCT_ID']}")
        print(f"Title: {study['Brief_Title']}")
        print(f"Status: {study['Overall_Status']}")
        print(f"Type: {study['Study_Type']}")
        print(f"Phase: {study['Phase']}")
        print(f"Conditions: {study['Conditions']}")
        print(f"Enrollment: {study['Enrollment_Count']} ({study['Enrollment_Type']})")
        print("-" * 70)

    print()
    print("=" * 70)
    print("Fields Included in CSV:")
    print("=" * 70)
    for i, field in enumerate(flattened[0].keys(), 1):
        print(f"{i:2d}. {field}")

    print()
    print("=" * 70)
    print("Next Steps:")
    print("=" * 70)
    print("1. Review the sample files in:", output_dir)
    print("2. Check CLINICALTRIALS_GUIDE.md for collection methods")
    print("3. Run the actual scraper in an unrestricted environment")
    print("4. Or download data manually from clinicaltrials.gov")
    print("=" * 70)


if __name__ == "__main__":
    main()
