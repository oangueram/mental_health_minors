"""
Etiquetes en anglès de les variables, traduïdes del disseny de registre oficial de l'INE
(dr_ESdEmenor_2023.xlsx i dr_ESdEhogar_2023.xlsx).

Les etiquetes són NEUTRES: descriuen què mesura la variable i com està codificada, no si és
un factor de risc o protector. La direcció de l'associació la calcula el pipeline a partir
dels valors SHAP.

Convencions de codificació després de data_loader.clean_survey_codes():
  - Preguntes Sí/No: 1 = Sí, 0 = No.
  - Necessitat no coberta (I1m, I2m, I3_*): 1 = Sí, 0 = No / no ho ha necessitat.
  - Problemes de l'habitatge (C22_*): 0 = Gens, 1 = Una mica, 2 = Molt.
Si una variable no és aquí, get_label() torna la descripció oficial en castellà.
"""

FEATURE_LABELS_EN = {
    # Identification and demographics (child)
    "CCAA": "Region (autonomous community)",
    "SEXOm": "Child sex (1 = male, 2 = female)",
    "EDADm": "Child age (years)",
    "Informante_1": "Informant is a household member (yes)",
    "RP_1": "Relationship of household member 1 to the child",
    "RP_2": "Relationship of household member 2 to the child",
    "RP_3": "Relationship of household member 3 to the child",
    "RP_4": "Relationship of household member 4 to the child",
    "A1m": "Child born abroad (1 = Spain, 2 = abroad)",
    "A2m": "Mother born abroad (1 = Spain, 2 = abroad)",
    "A3m": "Father born abroad (1 = Spain, 2 = abroad)",
    "A4_1m": "Spanish nationality (yes)",
    "A4_2m": "Foreign nationality (yes)",

    # Health status
    "B1m": "Perceived health, last 12 months (1 = very good ... 5 = very bad)",
    "B2_1am": "Ever had chronic allergy (yes)",
    "B2_2am": "Ever had asthma (yes)",
    "B2_3am": "Ever had diabetes (yes)",
    "B2_4am": "Ever had a malignant tumour (yes)",
    "B2_5am": "Ever had epilepsy (yes)",
    "B2_8am": "Ever had permanent injury from an accident (yes)",

    # Accidents
    "C1_1m": "Traffic accident, last 12 months (yes)",
    "C1_2m": "Accident at home, last 12 months (yes)",
    "C1_3m": "Leisure-time accident, last 12 months (yes)",
    "C1_4m": "Accident at school / nursery, last 12 months (yes)",

    # Healthcare use
    "F1m": "Time since last GP/paediatrician visit (1 = <4 weeks ... 4 = never)",
    "F1bm": "Number of GP/paediatrician visits, last 4 weeks",
    "F2m": "Time since last specialist visit (1 = <4 weeks ... 4 = never)",
    "F7m": "Blood/lab tests, last 12 months (yes)",
    "F8_1m": "Nurse or midwife visit, last 12 months (yes)",
    "F8_3m": "Speech therapist visit, last 12 months (yes)",
    "F9_1m": "X-ray, last 12 months (yes)",
    "F9_2m": "CT scan, last 12 months (yes)",
    "F9_3m": "Ultrasound, last 12 months (yes)",
    "F9_4m": "MRI, last 12 months (yes)",
    "F10_1m": "Homeopath visit, last 12 months (yes)",
    "F10_2m": "Acupuncturist visit, last 12 months (yes)",
    "F10_3m": "Naturopath visit, last 12 months (yes)",
    "F10_4m": "Other alternative-medicine visit, last 12 months (yes)",
    "F11m": "Time since last dentist visit (1 = <3 months ... 4 = never)",
    "F12_1m": "Last dental visit: check-up (yes)",
    "F12_2m": "Last dental visit: cleaning (yes)",
    "F12_3m": "Last dental visit: fillings / root canal (yes)",
    "F12_4m": "Last dental visit: extraction (yes)",
    "F12_5m": "Last dental visit: crowns / bridges (yes)",
    "F12_6m": "Last dental visit: gum treatment (yes)",
    "F12_7m": "Last dental visit: orthodontics (yes)",
    "F12_8m": "Last dental visit: fluoride (yes)",
    "F12_9m": "Last dental visit: other (yes)",
    "F13m": "Funding of last dentist visit (public / private)",
    "F14m": "Has any teeth (yes)",
    "F15_1m": "Teeth: has cavities (yes)",
    "F15_2m": "Teeth: has had extractions (yes)",
    "F15_3m": "Teeth: has fillings or sealants (yes)",
    "F15_4m": "Teeth: bleeding gums (yes)",
    "F15_5m": "Teeth: all healthy (yes)",
    "G1m": "Hospital admission, last 12 months (yes)",
    "G4m": "Day-hospital admission, last 12 months (yes)",
    "G5m": "Emergency department use, last 12 months (yes)",
    "G10_1m": "Insurance: public health system (yes)",
    "G10_2m": "Insurance: civil-servant mutual, public provider (yes)",
    "G10_3m": "Insurance: civil-servant mutual, private provider (yes)",
    "G10_4m": "Insurance: individual private policy (yes)",
    "G10_5m": "Insurance: employer private policy (yes)",
    "G10_6m": "Insurance: none (yes)",
    "G10_7m": "Insurance: other (yes)",
    "H1m": "Took any medication, last 2 weeks (yes)",
    "I1m": "Unmet medical care due to waiting lists (yes)",
    "I2m": "Unmet medical care due to transport problems (yes)",
    "I3_1m": "Unmet medical care due to cost (yes)",
    "I3_2m": "Unmet dental care due to cost (yes)",
    "I3_3m": "Could not afford prescribed medication (yes)",

    # Body and lifestyle
    "J1m": "Weight (kg)",
    "J2m": "Height (cm)",
    "J3m": "Perceived weight for height (1 = much higher ... 4 = lower than normal)",
    "IMC": "BMI category (1 = underweight ... 4 = obese)",
    "K1m": "Usual hours of sleep per day",
    "K2m": "Physical activity in free time (1 = none ... 4 = training several times/week)",
    "K3m": "Screen time on weekdays (1 = none, 2 = <1 h, 3 = 1 h or more)",
    "K4m": "Screen time at weekends (1 = none, 2 = <1 h, 3 = 1 h or more)",
    "L7m": "Where the child usually has breakfast",
    "L8_1m": "Breakfast: coffee, tea, cocoa (yes)",
    "L8_2m": "Breakfast: milk, yoghurt (yes)",
    "L8_3m": "Breakfast: bread, toast (yes)",
    "L8_4m": "Breakfast: biscuits, cereals, pastries (yes)",
    "L8_5m": "Breakfast: fruit (yes)",
    "L8_6m": "Breakfast: fruit or vegetable juice (yes)",
    "L8_7m": "Breakfast: eggs, cheese, ham (yes)",
    "L8_8m": "Breakfast: other food (yes)",
    "L9_1m": "Fresh fruit frequency (1 = daily ... 6 = never)",
    "L9_2m": "Meat frequency (1 = daily ... 6 = never)",
    "L9_3m": "Eggs frequency (1 = daily ... 6 = never)",
    "L9_4m": "Fish frequency (1 = daily ... 6 = never)",
    "L9_5m": "Pasta, rice, potatoes frequency (1 = daily ... 6 = never)",
    "L9_6m": "Bread, cereals frequency (1 = daily ... 6 = never)",
    "L9_7m": "Vegetables frequency (1 = daily ... 6 = never)",
    "L9_8m": "Legumes frequency (1 = daily ... 6 = never)",
    "L9_9m": "Cold meats frequency (1 = daily ... 6 = never)",
    "L9_10m": "Dairy frequency (1 = daily ... 6 = never)",
    "L9_11m": "Sweets / pastries frequency (1 = daily ... 6 = never)",
    "L9_12m": "Sugary soft drinks frequency (1 = daily ... 6 = never)",
    "L9_13m": "Fast food frequency (1 = daily ... 6 = never)",
    "L9_14m": "Salty snacks frequency (1 = daily ... 6 = never)",
    "L9_15m": "Natural juice frequency (1 = daily ... 6 = never)",
    "L10m": "Follows a special diet (yes)",
    "M1m": "Toothbrushing frequency (1 = never ... 5 = 3+ times/day)",
    "M2_1m": "Brushes teeth in the morning (yes)",
    "M2_2m": "Brushes teeth after meals (yes)",
    "M2_3m": "Brushes teeth at night (yes)",
    "N1m": "Exposure to indoor smoke (1 = daily ... 4 = never)",

    # Household (reference person)
    "ESTRATO": "Municipality size stratum (0 = >500k inhabitants ... 6 = <10k)",
    "SEXO": "Household reference person: sex (1 = male, 2 = female)",
    "EDAD": "Household reference person: age",
    "NADULTOS": "Number of adults in household",
    "NMENORES": "Number of minors in household",
    "A10": "Household reference person: education level (higher = more education)",
    "A11": "Household reference person: employment status",
    "A12": "Household type",
    "CLASE_PR": "Social class of reference person (1 = highest ... 6 = lowest)",
    "C22_1": "Housing problem: noise (0 = none ... 2 = a lot)",
    "C22_2": "Housing problem: bad smells (0 = none ... 2 = a lot)",
    "C22_3": "Housing problem: poor tap-water quality (0 = none ... 2 = a lot)",
    "C22_4": "Housing problem: dirty streets (0 = none ... 2 = a lot)",
    "C22_5": "Housing problem: industrial air pollution (0 = none ... 2 = a lot)",
    "C22_6": "Housing problem: other air pollution (0 = none ... 2 = a lot)",
    "C22_7": "Housing problem: lack of green areas (0 = none ... 2 = a lot)",
    "C22_8": "Housing problem: nuisance animals (0 = none ... 2 = a lot)",
    "C22_9": "Housing problem: crime / vandalism (0 = none ... 2 = a lot)",
    "D23_1": "Household income from work (yes)",
    "D23_2": "Household income: unemployment benefit (yes)",
    "D23_3": "Household income: retirement / widow pension (yes)",
    "D23_4": "Household income: disability pension (yes)",
    "D23_5": "Household income: child / family benefits (yes)",
    "D23_6": "Household income: housing benefits (yes)",
    "D23_7": "Household income: education benefits (yes)",
    "D23_8": "Household income: other regular benefit (yes)",
    "D23_9": "Household has no income source (yes)",
    "INGRESOS": "Net monthly household income (1 = <1,100 EUR ... 5 = >=3,800 EUR)",

    # Engineered features
    "SCREEN_H_WEEKDAY": "Screen hours per weekday",
    "SCREEN_H_WEEKEND": "Screen hours per weekend day",
    "SCREEN_H_AVG": "Average daily screen hours",
    "RATIO_SCREEN_SLEEP": "Screen hours / sleep hours",
    "SLEEP_DEFICIT": "Sleep deficit vs. age recommendation (hours)",
    "MINORS_PER_ADULT": "Minors per adult in household",
    "DIET_UNHEALTHY_INDEX": "Unhealthy / healthy food frequency ratio",
}


def get_label(code, codebook=None):
    """Etiqueta en anglès si existeix; si no, la descripció oficial en castellà; si no, el codi."""
    if code in FEATURE_LABELS_EN:
        return FEATURE_LABELS_EN[code]
    if codebook and code in codebook:
        return codebook[code]["description"]
    return code
