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
