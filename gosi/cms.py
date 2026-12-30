"""Client for GOSI's public website content API.

www.gosi.gov.sa is a single-page app: every URL returns the same empty shell,
and the text comes from anonymous, read-only GET endpoints on cmsapi.gosi.gov.sa.
This module reads those. It never calls the site's transactional services
(OTP, appointments, personal data) and needs no key.
"""

from __future__ import annotations

import http.client
import json
import time
import urllib.error
import urllib.parse
import urllib.request

BASE = "https://cmsapi.gosi.gov.sa/api/SharePoint/"
SITE = "https://www.gosi.gov.sa"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; content-reader/1.0)", "Accept": "application/json"}

# Every parameterless list endpoint the site itself uses.
LISTS = (
    "GetHeaderMenu", "GetFooterMenu", "GetFaqsList", "GetIndividualServicesList",
    "GetBusinessServicesList", "GeteServicesCategoryList", "GetContactUsContent",
    "GetSystemsAndRegulationsHomeList", "GetSystemsBooksList", "GetRightsAndResponsibilities",
    "GetUserGuidesList", "GetMobileAppsList", "GetPlatformsList", "GetQuickVerificationServicesList",
    "GetGosiCustomerCareServicesList", "GetGosiNumbersList", "GetBoardOfDirectorsList",
    "GetExecutiveManagementList", "GetAwardsList", "GetAnnualReportList", "GetStatisticLettersList",
    "GetMonthlyLettersList", "GetStatisticsAndDataHomeList", "GetOpenedDataList",
    "GetPortalStatisticsList", "GetServicesPerformanceList", "GetCustomerSatisfactionList",
    "GetBeneficiaryVoiceList", "GetFeedbackList", "GetCommunityParticipationHomeList",
    "GetConsultingsList", "GetCreativeIdeasList", "GetSocialMediaList", "GetMediaCenterHomeList",
    "GetAllNewsList", "GetAllEventsList", "GetInitiativesAndPartnershipsList",
    "GetInsuranceCultureList", "GetMediaReleasesList", "GetGosiMagazineList",
    "GetBannerList", "GetPopupList", "GetSearchAutocompleteList",
)


def get(endpoint: str, *, lang: str = "ar", timeout: float = 25, attempts: int = 3, **params: str) -> dict:
    """One content request, decoded. Retries upstream hiccups, not 4xx."""
    url = BASE + endpoint + "?" + urllib.parse.urlencode({**params, "lang": lang})
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as exc:
            if exc.code < 500 and exc.code != 429 or attempt == attempts:
                raise
        # The site drops connections under load; urllib raises that as a bare OSError, not a URLError.
        except (OSError, http.client.HTTPException, json.JSONDecodeError):
            if attempt == attempts:
                raise
        time.sleep(0.6 * attempt)
    raise RuntimeError("unreachable")
