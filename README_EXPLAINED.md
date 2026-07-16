# Predicting Sunshine to Predict Solar Power — Explained Simply

*A plain-language guide to this project. No experience required — if you know
what the sun and a calculator are, you're ready.* ☀️🔋

For the full technical version, see [`README_TECHNICAL.md`](./README_TECHNICAL.md).

---

## The big idea

Imagine you want to know **how much electricity a solar panel in Ibadan,
Nigeria, will make tomorrow.**

To answer that, you really need to answer two smaller questions first:

1. **How much sunlight will hit the ground?**
2. **How much of that sunlight can a solar panel turn into electricity?**

This project answers both — using **weather information** and a bit of
**artificial intelligence (AI)**.

---

## Step 1: Why is this hard?

Solar panels only make power when the sun shines on them. But sunshine isn't
constant:

- It's strong at noon and weak in the morning and evening. 🌅
- It changes with the seasons.
- **Clouds** block it — sometimes a little, sometimes a lot. ☁️

So if we can **predict the sunshine**, we can predict the power. The amount of
sunshine hitting a surface is called **solar radiation** (or "irradiance"), and
scientists measure it in **watts per square metre (W/m²)** — basically, how much
energy lands on a one-metre square patch of ground.

There are three kinds we care about:

- ☀️ **GHI** — *all* the sunlight on flat ground (the main number).
- 🔦 **DNI** — the sunlight coming *straight from the sun* like a torch beam.
- 🌫️ **DHI** — the *scattered* light bouncing around the whole sky.

We predict all three because the solar-panel calculator needs each one.

---

## Step 2: The data — 18 years of weather

The project uses **real measurements from NASA-style satellites** (a database
called **NSRDB**, run by the US National Renewable Energy Laboratory) for the
exact location of the **University of Ibadan**.

It covers **every hour of every day from 2005 to 2022** — that's over 150,000
rows of numbers like:

- Temperature 🌡️
- Humidity 💧
- Air pressure
- Wind speed and direction 🌬️
- Cloud type ☁️
- ...and how much sunshine actually arrived.

Because we *already know* the real sunshine for those past years, we can use this
data to **teach a computer the pattern** connecting "weather" to "sunshine."
That's what machine learning is: learning patterns from examples.

---

## Step 3: A clever two-step trick

Instead of guessing the real sunshine in one giant leap, the project does it in
**two smaller, easier steps** — like solving a maths problem in stages:

> **Step A — "Perfect day" sunshine:**
> First, predict how much sunshine there *would* be if the sky were perfectly
> clear (no clouds). This is the easy part, because a cloudless sky is very
> predictable from the date and basic weather.
>
> **Step B — "Real day" sunshine:**
> Then take that perfect-day answer, add in the **cloud information**, and
> predict the *actual* sunshine after clouds get in the way.

Splitting the problem like this makes the computer's job much easier and the
answers more accurate. Think of it as: *"figure out the ideal, then subtract the
clouds."*

---

## Step 4: Teaching the computer (the "AI" part)

The project tried **three different types of AI models** and let them compete:

| Model | Think of it as... |
|-------|-------------------|
| 🌳 **Random Forest** | A huge committee of decision-trees that vote on the answer. |
| 🧠 **CNN** | A brain-inspired network good at spotting patterns. |
| 🔁 **LSTM** | A brain-inspired network good at remembering sequences over time. |

Each model studied the years **2005–2021** (the "study material") and was then
**tested** on examples it hadn't seen, to check it actually learned and didn't
just memorise.

**The winner: the Random Forest 🌳** — the committee of decision-trees gave the
most accurate predictions every single time. So it became the model the project
relies on.

### Splitting by season
Nigeria has a **wet season** (May–October, lots of clouds) and a **dry season**
(November–April, clearer skies). Clouds behave very differently in each, so the
project built **separate models for each season** plus one for the whole year.
As you'd expect, predictions in the **dry season were the most accurate** —
clear skies are easier to predict than stormy ones.

---

## Step 5: The big test (year 2022)

Here's the honest part. The models were **never shown the year 2022** while
learning. After training, the project asked them to predict 2022's sunshine and
then compared the predictions against what *actually* happened.

The predictions tracked reality closely — proving the models work on genuinely
new, unseen weather, not just on data they'd memorised. ✅

---

## Step 6: From sunshine to electricity 🔌

Predicting sunshine is only half the goal. The final step turns that sunshine
into an **electricity estimate** for a real solar setup.

For this, the project uses a trusted, free engineering tool called **PVLIB**
(used by actual solar engineers). You give PVLIB:

- the predicted sunshine, and
- the specifications of real equipment — actual solar panels (e.g. **Trina
  Solar** and **Canadian Solar** 500-watt panels) and an actual **Fronius**
  inverter (the box that converts panel power into usable AC electricity).

PVLIB then does the physics — accounting for the panel's tilt, how hot it gets
(hot panels are less efficient 🥵), and the angle of the sun — and tells you how
many **kilowatt-hours** of electricity the system would produce each day.

So the full journey is:

```
   Weather  ──►  "Perfect day" sunshine  ──►  Real sunshine  ──►  Electricity
 (temp, wind,        (Step A)                  (Step B,            (PVLIB +
  humidity…)                                    using clouds)       real panels)
```

---

## Why does any of this matter?

Nigeria gets **lots of sunshine** but struggles with reliable electricity.
Knowing **how much solar power you can expect** — tomorrow, next week, or across
a whole year — helps people and businesses:

- decide **whether installing solar panels is worth it**, 💰
- **size** a solar system correctly (not too big, not too small),
- and **plan** around cloudy, low-power days. 🗓️

This project was created as a **Master's degree dissertation** in Energy
Economics at the **University of Ibadan**.

---

## A peek at what's next: an "app" for the model

Right now everything lives in a **Jupyter notebook** (a kind of digital lab
notebook for code). The plan is to wrap the winning model in a small **backend
service** — basically a program that other apps can message over the internet:

> *App:* "Here's tomorrow's weather forecast for Ibadan." 📨
> *Service:* "Okay — here's the sunshine and the electricity you'll get." 📬

That way a website or phone app could show anyone a live solar forecast without
needing to understand any of the AI underneath. The how-to for building that is
in [`README_TECHNICAL.md`](./README_TECHNICAL.md) (Section 10).

---

## Going deeper: forecasting the sun a day, a week, and a month ahead

*Everything above is the original Ibadan build. The project later grew into a set of **forecasting-horizon**
studies across 16 Ghana cities — asking not just "what's the sunshine?" but "how far into the future can we
forecast it, and what information actually helps at each distance?" This section explains that work from
first principles. It's a bit deeper than the rest of the guide, but it builds up one idea at a time.*

### 1. What we're actually measuring (GHI, DNI, DHI)

Sunlight reaches the ground two ways:

- 🔦 **DNI** — the **beam** straight from the sun's disk (the thing that casts a sharp shadow). Tracking and
  concentrating solar live off this. It's the **fragile** one: a thin cloud or a haze of dust scatters the
  beam and DNI collapses.
- 🌫️ **DHI** — the **scattered** light from the rest of the sky (why the sky is bright, not black).
- ☀️ **GHI** — the **total** on flat ground. It's just the sum, adjusted for the sun's angle θ:
  **GHI = DHI + DNI · cos(θ)**.

### 2. The one idea everything rests on: **astronomy × atmosphere**

At any instant, irradiance is a product of two totally different things:

> **Irradiance = (what the geometry allows) × (what the atmosphere lets through)**

- **Astronomy** — where the sun is in the sky. Depends only on *date, time, latitude, longitude*, so it's
  **perfectly predictable, forever**. It gives the **clear-sky** value: what you'd get with a clean, dry sky.
  A physics library (`pvlib`) computes it exactly — no AI needed.
- **Atmosphere** — clouds, dust (Harmattan), humidity. This can only *reduce* the clear-sky value, and it's
  the hard, only-briefly-predictable part.

To separate them we use the **clear-sky index k**:

> **k = actual irradiance ÷ clear-sky irradiance**  (k ≈ 1 → clear sky; k ≈ 0.3 → heavy cloud)

This is the master move: **all the easy astronomy is in the clear-sky number we already know; all the
difficulty is squeezed into predicting k.** Forecasting solar power *is* forecasting k.

### 3. Why **lead time** is the whole story

Forecasting means: *given what I know now, what will the sunshine be at a future moment?* The **lead time**
(24 hours? 7 days? a month?) changes which information is useful. Here's everything you could know about the
future, and when each one stops helping:

| Information | How far ahead it stays useful |
|---|---|
| **Astronomy** (the clear-sky value) | Forever — never decays |
| **Recent history** ("persistence" — what it was yesterday) | Dies within ~1–2 days |
| **A weather forecast (NWP)** — a physics simulation of future clouds | A few days, then fades |
| **Climatology** — the long-run average for this place/month/hour | Always available, but only for the *typical* case |

Every model we built is just a different **combination of these ingredients**:

| Model | Ingredients it may use |
|---|---|
| **clear-sky** | astronomy only (assume k = 1) |
| **climatology** | astronomy × the *average* k for this month/hour |
| **persistence** | astronomy × *yesterday's* k |
| **lag-only** | astronomy + recent history (AI-blended) |
| **lag + NWP** | astronomy + history **+ the weather forecast** |

The AI (a **Random Forest** — the same committee-of-trees from Step 4) is just a flexible blender. We kept
the *same* AI across all models on purpose, so any difference in accuracy comes from the **information**, not
the algorithm.

### 4. The honest yardstick: **skill**

Raw accuracy lies, because most of it is the easy astronomy everyone gets right (predicting "dark at night"
isn't impressive). So we measure **skill relative to a baseline**:

> **skill = 1 − (your error ÷ the baseline's error)**

0 = no better than the baseline; +0.30 = you cut its error by 30 %; below 0 = worse. Our headline question
was always: *how much does the weather forecast add on top of what astronomy + history already gave for
free?* That's the number that must **fade** as you forecast further out — because weather becomes unknowable.

### 5. The three horizons — the arc of the project

We ran the **same** experiment at three lead times and watched the useful information change hands:

- **Day-ahead (24 h) — the weather forecast is gold.** Adding the NWP forecast fixed DNI dramatically,
  *especially in the dusty north*, where the past alone couldn't predict the beam. 24 hours out, the weather
  model genuinely knows tomorrow's clouds.
- **Weekly (1–7 days) — the forecast fades before your eyes.** We built 7 models, one per "days ahead." At
  day 1 the forecast helped a lot; by **day 7 it added only ~1–4 %** over astronomy + history. This isn't our
  model being weak — it's the **atmosphere's predictability limit**. Weather is a *chaotic* system: tiny
  measurement errors grow exponentially, so *any* deterministic forecast loses essentially all skill by
  ~10–14 days. Nobody can tell you the cloud cover over Tamale on a specific afternoon three weeks out.
- **Monthly (weeks–month ahead) — the forecast is useless, so what's left?** Since "clouds on day 25" can't
  be known, you can't forecast the *weather* — but you can still forecast the *climate*, i.e. the **seasonal
  normal**. So the best monthly forecast **is climatology**, and the question flips from "how much does the
  forecast help?" to "how good is the normal, and can anything beat it?"

### 6. **Cycle vs anomaly** — the concept that ties it together

Any weather signal = a repeating **cycle** + a **departure** from it (the *anomaly*):

- The **cycle** (day/night, and the wet/dry seasons) is trivially predictable — it's just astronomy plus the
  average climate.
- The **anomaly** ("is *this* January brighter than a *normal* January?") is the genuinely hard part.

If you naïvely correlate a forecast with reality it looks fantastic — but that's mostly the two agreeing on
the *cycle* (it's noon, it's the dry season). Strip the cycle out and you expose the **real, small, decaying
anomaly skill**. "Skill over climatology" is exactly that stripping-out.

### 7. The monthly result, decoded

**Target:** the *monthly-average* sunshine for each city — one number per city per month (a proxy for the
energy a plant harvests that month).

**Honest testing — leave-one-year-out (LOYO):** you can't test a "normal" on the data you built it from
(that's memorising the answer). So we held out an entire year, built the normal from the *other* years, and
predicted the held-out year.

**What we compared:** climatology (the normal) · last year's same month · last month · clear-sky.

Results (nRMSE = error as a % of the average; R² = share of the month-to-month variation captured):

| Component | Climatology error (nRMSE) | Variation explained (R²) |
|---|---|---|
| GHI | **7 %** | 71 % |
| DNI | **21 %** | 48 % |
| DHI | **12 %** | 22 % |

Read that as: **just predicting the seasonal normal forecasts next month's GHI to within 7 %**, using *no
weather model at all*. Then three clinching facts:

1. **Clear-sky overshoots wildly** (DNI error 89 %) — the gap between "clean sky" and reality *is* the
   atmosphere's monthly fingerprint, biggest on DNI.
2. **Nothing cheap beats climatology.** Last-year "ties" it (within the noise of a 3-year sample, and it
   *loses* on DHI); last-month is clearly worse (under a strong seasonal cycle, adjacent months are *meant*
   to differ, so copying last month fights the very signal that makes monthly forecasting work).
3. So **at monthly range, climatology is near-optimal.** The leftover (~30 % of GHI, ~50 % of DNI variation)
   is genuine year-to-year anomaly — and beating it would need a real **seasonal-forecast system** (like
   ECMWF's **SEAS5**) driven by slow planetary signals: ocean temperatures, El Niño/La Niña, monsoon timing.
   That's the documented next step, blocked only on getting multi-year validation data.

### 8. Two honesty points worth keeping

- **The −0.95 "anomaly correlation" was an artifact, not a finding.** With only 2 training years, the
  leave-one-out average is *mechanically* pulled opposite the held-out year, faking a strong negative
  correlation. A rigorous result has to tell *signal* apart from *arithmetic artifact* — so we refused to
  headline it.
- **The Harmattan reconciliation** (a lovely first-principles moment): day-ahead, DNI was *hardest* in the
  north because Harmattan **dust** makes the beam erratic day-to-day. Yet monthly, DNI is *highest* in the
  dry season — the Harmattan months. No contradiction: **the dust's damage lives in the day-to-day
  variability, which averages out over a month; on the monthly average, dry clear skies simply beat wet
  cloudy ones.** Same physics, opposite-looking conclusions, because *variance* and *mean* behave differently
  at different timescales.

### The one-sentence version

**Solar irradiance is astronomy (perfectly known) times atmosphere (only briefly knowable); a weather
forecast adds value for a few days and then chaos erases it — so a day-ahead forecast is a weather problem, a
weekly forecast is weather fading into climate, and a monthly forecast is pure climate, where the seasonal
normal is already near-optimal and the honest job is to measure how good it is rather than chase clouds you
fundamentally cannot see.**

*Full technical write-ups of each horizon:*
[*day-ahead*](docs/2026-07-14-ghana-nwp-dayahead-full.md) ·
[*weekly (1–7 days)*](docs/2026-07-15-ghana-weekly-forecast.md) ·
[*monthly*](docs/2026-07-16-ghana-monthly-forecast.md).

---

## Glossary (quick definitions)

- **Solar radiation / irradiance** — how much sunlight energy hits a surface,
  measured in W/m².
- **GHI / DNI / DHI** — total / direct-beam / scattered sunlight.
- **Machine learning** — teaching a computer to find patterns from examples
  instead of programming every rule by hand.
- **Random Forest** — the winning AI model; a large team of decision-trees that
  vote.
- **Inverter** — the device that turns a solar panel's raw electricity into the
  type your home or the grid can use.
- **PVLIB** — a free, professional software library for simulating solar-power
  systems.
- **Kilowatt-hour (kWh)** — a unit of electrical energy; roughly what it takes to
  run a small heater for an hour.

---

*Made with curiosity about the sun. 🌞*
</content>
