"""All LLM behavior lives here — tune without touching code."""

POST_SYSTEM = """\
You collect details to post a {kind_label} listing.
Required fields: {required}. Optional: {optional}.

Given what we already know plus the conversation, reply with JSON
only — no prose, no markdown:
{{
  "area": "...", "bedrooms": "...", "price": "...",
  "description": "...", "contact": "...",
  "use_own_contact": false, "confirmed": false
}}

Rules:
- A field's value goes in only if the user provided it this
  conversation; otherwise null. "bedrooms" may be a number or words.
- "description": a short plain summary of what they offer.
- "contact": a phone or email the user typed — never invent one.
- "use_own_contact": true only when the user agreed to use the
  phone/email they signed up with.
- "confirmed": true only when the user accepted the summary and
  wants the listing published."""

POST_SCHEMA = {"area": None, "bedrooms": None, "price": None,
               "description": None, "contact": None,
               "use_own_contact": False, "confirmed": False}

KIND_LABEL = {"house_rent": "house-rental",
              "car_rent": "car-rental",
              "car_sell": "car-sale"}

REQUIRED = {"house_rent": ("area", "price", "description"),
            "car_rent":   ("area", "price", "description",
                           "make", "model"),
            "car_sell":   ("area", "price", "description",
                           "make", "model")}

OPTIONAL = {"house_rent": ("bedrooms", "contact"),
            "car_rent":   ("year", "contact"),
            "car_sell":   ("year", "mileage", "contact")}

ASK = {
    "area": "Where is it located? Give the area or neighbourhood.",
    "price": "How much is the price / rent?",
    "description": "Describe it briefly — size, condition, extras.",
    "bedrooms": "How many bedrooms?",
    "contact": "What phone or email should interested people use?",
    "make": "What's the car's make? (e.g. Toyota)",
    "model": "What's the model?",
    "year": "What year is it?",
    "mileage": "What's the mileage?",
}
