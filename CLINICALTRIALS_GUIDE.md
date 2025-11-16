# ClinicalTrials.gov Data Collection Guide

## Overview

This guide explains how to collect clinical trial data for Boston Children's Hospital from ClinicalTrials.gov.

## Quick Summary

**Goal**: Scrape all clinical trials associated with Boston Children's Hospital from ClinicalTrials.gov

**Challenge**: The API may be blocked in certain environments (returns 403 Forbidden)

**Solutions**:
1. Use the provided Python scripts in an unrestricted environment
2. Download data manually from the website
3. Use the ClinicalTrials.gov bulk download option

---

## Method 1: Automated Scraping (Recommended)

### Prerequisites

```bash
pip install requests loguru pytrials
```

### Scripts Available

1. **clinicaltrials_scraper.py** - Direct API v2 implementation
2. **clinicaltrials_scraper_v2.py** - pytrials library wrapper

### Running the Scraper

```bash
python clinicaltrials_scraper_v2.py
```

This will:
- Search for all trials associated with "Boston Children's Hospital"
- Save results to `data/clinicaltrials/bch_clinical_trials_[timestamp].csv`
- Save raw JSON to `data/clinicaltrials/bch_clinical_trials_[timestamp].json`

### Troubleshooting

If you get **403 Forbidden** errors:
- The API may be blocked by firewall/proxy
- Try running from a different network/environment
- Use Method 2 (manual download) instead

---

## Method 2: Manual Download

### Using the Web Interface

1. Visit: https://clinicaltrials.gov/search
2. Search for: `Boston Children's Hospital`
3. Use filters:
   - **Sponsor/Collaborator**: Boston Children's Hospital
   - **Location**: Boston Children's Hospital, Boston, MA
4. Export options:
   - Click "Download" button
   - Select "All studies" or set page size
   - Choose CSV or JSON format

### Search Query Examples

| Query Type | Search String | Purpose |
|------------|---------------|---------|
| Sponsor | `SEARCH[LeadSponsorName]Boston Children's Hospital` | Find trials sponsored by BCH |
| Location | `SEARCH[LocationFacility]Boston Children's Hospital` | Find trials conducted at BCH |
| Combined | Both of the above with OR | Get all BCH-related trials |

---

## Method 3: Bulk Data Download

ClinicalTrials.gov provides bulk downloads of all data:

1. Visit: https://clinicaltrials.gov/data-about-studies/download-clinical-trial-data
2. Download the complete dataset (updated monthly)
3. Filter locally for Boston Children's Hospital

### Filtering Downloaded Data

```python
import pandas as pd

# Load the bulk data
df = pd.read_csv('AllPublicXML.zip')  # Or JSON format

# Filter for Boston Children's Hospital
bch_trials = df[
    (df['LeadSponsorName'].str.contains("Boston Children", na=False)) |
    (df['CollaboratorName'].str.contains("Boston Children", na=False)) |
    (df['LocationFacility'].str.contains("Boston Children", na=False))
]

# Save filtered results
bch_trials.to_csv('bch_trials.csv', index=False)
```

---

## Fields to Query

The following fields are most relevant for research analysis:

### Identification
- `NCTId` - Unique trial identifier (e.g., NCT00001234)
- `BriefTitle` - Short title
- `OfficialTitle` - Full official title

### Status & Dates
- `OverallStatus` - Current status (Recruiting, Completed, etc.)
- `StartDate` - Study start date
- `CompletionDate` - Study completion date
- `PrimaryCompletionDate` - Primary outcome completion
- `LastUpdatePostDate` - Last modified date

### Study Design
- `StudyType` - Interventional, Observational, etc.
- `Phase` - Phase 1, 2, 3, 4, or N/A
- `DesignAllocation` - Randomized, Non-randomized, etc.
- `DesignInterventionModel` - Parallel, Crossover, etc.
- `DesignPrimaryPurpose` - Treatment, Prevention, Diagnostic, etc.
- `DesignMasking` - Blinding information

### Medical Information
- `Condition` - Medical conditions studied
- `Intervention` - Treatments/interventions tested
- `PrimaryOutcomeMeasure` - Primary endpoints
- `SecondaryOutcomeMeasure` - Secondary endpoints

### Enrollment
- `EnrollmentCount` - Number of participants
- `EnrollmentType` - Actual or Anticipated
- `Gender` - Gender eligibility (All, Male, Female)
- `MinimumAge` - Minimum age requirement
- `MaximumAge` - Maximum age requirement

### Organization
- `LeadSponsorName` - Primary sponsor
- `CollaboratorName` - Collaborating organizations
- `ResponsiblePartyType` - Who is responsible for the trial

### Location
- `LocationFacility` - Study site names
- `LocationCity` - Cities
- `LocationState` - States
- `LocationCountry` - Countries

### Detailed Information
- `BriefSummary` - Study summary (2-3 paragraphs)
- `DetailedDescription` - Detailed protocol description
- `EligibilityCriteria` - Inclusion/exclusion criteria

---

## API Query Examples

### Basic Search (API v2)

```python
import requests

url = "https://clinicaltrials.gov/api/v2/studies"
params = {
    "query.term": "Boston Children's Hospital",
    "pageSize": 100,
    "format": "json"
}

response = requests.get(url, params=params)
data = response.json()

studies = data.get("studies", [])
next_page_token = data.get("nextPageToken")
```

### Advanced Search with Filters

```python
params = {
    "query.cond": "cancer",  # Specific condition
    "query.term": "Boston Children's Hospital",
    "filter.overallStatus": "RECRUITING",  # Only recruiting studies
    "pageSize": 100
}
```

### Pagination

```python
all_studies = []
page_token = None

while True:
    params = {
        "query.term": "Boston Children's Hospital",
        "pageSize": 100
    }
    if page_token:
        params["pageToken"] = page_token

    response = requests.get(url, params=params)
    data = response.json()

    studies = data.get("studies", [])
    all_studies.extend(studies)

    page_token = data.get("nextPageToken")
    if not page_token:
        break
```

---

## Data Structure

### API Response Format

```json
{
  "studies": [
    {
      "protocolSection": {
        "identificationModule": {
          "nctId": "NCT00001234",
          "briefTitle": "Study Title",
          "officialTitle": "Full Official Title"
        },
        "statusModule": {
          "overallStatus": "RECRUITING",
          "startDateStruct": {"date": "2024-01-01"},
          "completionDateStruct": {"date": "2025-12-31"}
        },
        "sponsorCollaboratorsModule": {
          "leadSponsor": {"name": "Boston Children's Hospital"},
          "collaborators": [...]
        },
        "conditionsModule": {
          "conditions": ["Cancer", "Leukemia"]
        },
        "armsInterventionsModule": {
          "interventions": [...]
        },
        ...
      }
    }
  ],
  "nextPageToken": "ABC123..."
}
```

---

## Expected Results

For **Boston Children's Hospital**, you should expect:
- **2,000-5,000+** clinical trials (as of 2024)
- Mix of:
  - Pediatric studies (primary focus)
  - Rare diseases
  - Cancer/oncology
  - Genetic disorders
  - Surgical innovations

### Sample Statistics

Based on typical academic medical centers:
- **Status Distribution**:
  - Active/Recruiting: ~20-30%
  - Completed: ~50-60%
  - Terminated/Withdrawn: ~10-15%
  - Other: ~5-10%

- **Phase Distribution**:
  - Early Phase 1: ~10%
  - Phase 2: ~25%
  - Phase 3: ~15%
  - Phase 4: ~10%
  - N/A (Observational): ~40%

---

## Analysis Recommendations

### 1. Temporal Analysis
- Track trial initiation trends over time
- Identify emerging research areas
- Compare completion rates by year

### 2. Disease Focus
- Count trials by condition
- Identify primary research areas
- Map to hospital departments

### 3. Collaboration Network
- Map collaborator relationships
- Identify frequent partners
- Analyze multi-site trials

### 4. Geographic Distribution
- Map study locations
- Identify international trials
- Analyze site selection patterns

### 5. Outcome Analysis
- Review primary endpoints
- Categorize by outcome type
- Link to publication records (via PubMed)

---

## Integration with PubMed Data

Since this repository already has PubMed data for Boston Children's Hospital, you can:

1. **Link trials to publications**:
   - Search PubMed for NCT IDs
   - Match publication dates to trial completion
   - Analyze time-to-publication

2. **Compare datasets**:
   - Clinical trial focus vs. publication output
   - Identify unpublished trials
   - Track translational research pathways

3. **Combined analysis**:
   - Cross-reference conditions/interventions
   - Map clinical research to basic science
   - Identify research themes

---

## Next Steps

1. **Choose your method**:
   - Try the automated scripts in an unrestricted environment
   - OR download data manually from the website

2. **Collect the data**:
   - Aim for complete historical data
   - Include all statuses (not just active)
   - Save both CSV (for analysis) and JSON (for archival)

3. **Validate the data**:
   - Check for duplicates
   - Verify BCH affiliation
   - Review data completeness

4. **Integrate with existing data**:
   - Link to PubMed publications
   - Cross-reference researchers
   - Build comprehensive research database

---

## Resources

- **ClinicalTrials.gov**: https://clinicaltrials.gov
- **API Documentation**: https://clinicaltrials.gov/data-api/api
- **Bulk Downloads**: https://clinicaltrials.gov/data-about-studies/download-clinical-trial-data
- **Search Help**: https://clinicaltrials.gov/search-help
- **Field Definitions**: https://clinicaltrials.gov/data-about-studies/learn-about-data-fields

---

## Support

If you encounter issues:
1. Check the API status page
2. Verify your network allows access to clinicaltrials.gov
3. Try the manual download option
4. Contact ClinicalTrials.gov support for API access issues
