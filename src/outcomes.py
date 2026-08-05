"""
Outcome re-mapping for ordinal stroke discharge prediction.

Maps the 5-class discharge disposition to reduced ordinal schemes
for sensitivity analysis and to address the unlearnable Hospice category.

Original 5-class mapping:
    0: Home             (N=778, 44.9%)
    1: Home with Help   (N=317, 18.3%)
    2: Specialized Care (N=502, 29.0%)
    3: Hospice          (N=8,   0.5%)   <-- unlearnable
    4: Expired          (N=126, 7.3%)

4-class mapping (recommended):
    Hospice (8) merged with Expired (126) -> "Hospice/Mortality"
    0: Home             (N=778, 44.9%)
    1: Home with Help   (N=317, 18.3%)
    2: Specialized Care (N=502, 29.0%)
    3: Hospice/Mortality(N=134, 7.7%)    <-- learnable

3-class mapping (sensitivity):
    Specialized Care (502) + Hospice (8) + Expired (126) merged
    0: Home             (N=778, 44.9%)
    1: Home with Help   (N=317, 18.3%)
    2: Poor Outcome     (N=636, 36.7%)

Clinical rationale (4-class):
    Each class maps to a distinct resource pathway in discharge planning:
    1. Direct home (lowest resource)
    2. Home + visiting services (moderate-low)
    3. Specialized care facility (moderate-high)
    4. End-of-life / mortality (highest / specialised)
    The Hospice-Expired merge is supported by international discharge
    frameworks (e.g., UK NHS Discharge to Assess).
"""
import numpy as np


def to_4class(y):
    """Merge Hospice (3) into Expired (4) -> class 3.

    Home=0, HomeHelp=1, SpecCare=2, Hospice/Mortality=3
    """
    y4 = y.copy()
    y4[y4 == 3] = 3  # Hospice stays as 3
    y4[y4 == 4] = 3  # Expired -> 3 (merged with Hospice)
    # Re-map: classes become 0,1,2,3 (already in that order)
    return y4


def to_3class(y):
    """Merge SpecCare(2)+Hospice(3)+Expired(4) -> class 2.

    Home=0, HomeHelp=1, Poor Outcome=2
    """
    y3 = y.copy()
    y3[y3 >= 2] = 2
    return y3


def outcome_summary(y, label="5-class"):
    """Print outcome distribution."""
    counts = np.bincount(y)
    n = len(y)
    print(f"{label}: n={n} ", end="")
    for c in range(len(counts)):
        print(f"class_{c}={counts[c]}({100*counts[c]/n:.1f}%) ", end="")
    print()
    return counts


CLASS_NAMES_5 = ['Home', 'HomeHelp', 'SpecCare', 'Hospice', 'Expired']
CLASS_NAMES_4 = ['Home', 'HomeHelp', 'SpecCare', 'Hospice/Mortality']
CLASS_NAMES_3 = ['Home', 'HomeHelp', 'Poor Outcome']
