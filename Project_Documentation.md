# Summative Lab – Customer Reviews Analysis
**NLP · Time Series · Neural Networks** | dataset: `amazon_reviews_lab.csv` | workflow: CRISP-DM

> 📄 *Narrative documentation exported from the executed notebook `Customer_Reviews_Analysis.ipynb` (code hidden; outputs and figures kept).*

## 📘 Business Understanding & Data Understanding (all three models)

### Business context
An analytics firm supports e-commerce clients who receive far more customer reviews than they can read. One dataset answers three questions:

| Model | Business question | Deliverable | Success criterion |
|---|---|---|---|
| **1 · NLP** | What do customers say, and what separates happy from unhappy reviews? | Clean tokens, ranked words / bigrams / trigrams by sentiment | Interpretable themes; leaner vocabulary; preprocessing does not hurt a classifier |
| **2 · Time series** | Is review volume growing? Is satisfaction improving? What volume should we plan for? | Trend, seasonality, 12-month volume forecast | Forecast beats naïve baselines; residuals are white noise |
| **3 · Neural network** | Can the 1–5★ rating be predicted from the review text? | Trained classifier + error analysis | Macro-F1 and per-class recall beat the majority baseline (58 % of reviews are 5★) |

### Data understanding
* **997 reviews × 9 columns**, 40 products, no missing values, no duplicate texts. Columns: `product_id`, `rating` (target), `review_text`, `review_summary`, three date fields, `sentiment_label`, `review_length_words`.
* **Imbalanced target:** 5★ 58.2 % · 4★ 18.9 % · 3★ 9.4 % · 1★ 8.7 % · 2★ 4.8 %.
* **`sentiment_label` is a recode of `rating`** → used for description only, never as a predictor (leakage).
* **Text:** median 67 words (max 2,079); contains HTML entities, contractions, digits.
* **Time:** May-2000 → Jul-2014, but 97 % of reviews fall in Jan-2010 → Jun-2014; earlier months are mostly empty and Jul-2014 is partial.
* **Domain:** mostly Nook / Kindle e-readers, TV mounts, HDMI cables, SD cards (plus one film DVD).

### CRISP-DM map of this notebook
| CRISP-DM phase | Where it appears |
|---|---|
| Business understanding | This cell and the opening of each Part |
| Data understanding | 1.1 · 2.1 · 3.1 |
| Data preparation | 1.2 · 2.1.3 / 2.2 · 3.1 |
| Modelling | 1.3–1.4 · 2.3–2.4 · 3.2–3.6 |
| Evaluation | 1.5 · 2.5–2.7 · 3.4, 3.7–3.9 |
| Deployment | Out of scope (not covered in this lab) |

> Every code cell is followed by four short bullets: **What · Why/relevance · Output → interpretation · Action**. Each Part ends with a **Technical conclusion** and **Business recommendations**. An **Appendix** checks every ask of the lab brief and skeleton.

---
# Part 0 – Setup and Data Loading

### 0.1 Import all libraries (grouped by model)

    Libraries loaded | TensorFlow 2.22.0 | PyTorch available: False


- **What:** Imports every library used in the notebook in one cell, grouped as Shared · NLP · Time series · Neural networks. PyTorch is imported inside `try/except`.
- **Why / relevance:** One place for dependencies makes the notebook reproducible; the grouping shows which tool serves which model.
- **Output → interpretation:** Prints the TensorFlow version and `PyTorch available: False` — PyTorch is not installed in this environment.
- **Action:** Nothing to fix. The PyTorch cell in 3.6 skips itself when `TORCH_OK` is False.

### 0.2 Reproducibility, plot style and NLTK resources

    Seed = 42 | NLTK resources ready


- **What:** Fixes random seeds (42), sets plot style/colours, downloads the NLTK tokenizer, stop-word and WordNet data.
- **Why / relevance:** Identical results on every run; NLTK resources are required for tokenising and lemmatising.
- **Output → interpretation:** Prints `Seed = 42 | NLTK resources ready`.
- **Action:** If a download fails, run in an environment with internet access.

### 0.3 Load and validate the dataset

    File : amazon_reviews_lab.csv
    Shape: (997, 9)





<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>product_id</th>
      <th>rating</th>
      <th>review_text</th>
      <th>review_summary</th>
      <th>review_time_raw</th>
      <th>unix_review_time</th>
      <th>timestamp</th>
      <th>sentiment_label</th>
      <th>review_length_words</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>6301977173</td>
      <td>2</td>
      <td>This film is definitely not for anyone who is especially fond of the independent, delightfully manipulativ...</td>
      <td>The best of Mark Twain's work - left out!</td>
      <td>05 12, 2000</td>
      <td>9.580896e+08</td>
      <td>2000-05-12</td>
      <td>negative</td>
      <td>302</td>
    </tr>
    <tr>
      <th>1</th>
      <td>6301977173</td>
      <td>5</td>
      <td>This movie was playing at Radio City Music Hall back in the days of the movie/stage show formt. It was als...</td>
      <td>The best Tom Sawyer i ever saw.</td>
      <td>08 26, 2002</td>
      <td>1.030320e+09</td>
      <td>2002-08-26</td>
      <td>positive</td>
      <td>168</td>
    </tr>
    <tr>
      <th>2</th>
      <td>6301977173</td>
      <td>1</td>
      <td>I would love to buy this movie as I have been to Hannibal Missouri and been to all the Mark Twain atractio...</td>
      <td>Why no Widescreen?</td>
      <td>08 6, 2005</td>
      <td>1.123286e+09</td>
      <td>2005-08-06</td>
      <td>negative</td>
      <td>60</td>
    </tr>
  </tbody>
</table>
</div>



- **What:** Loads the CSV, asserts that the required columns exist, prints the shape and previews three rows.
- **Why / relevance:** A schema check stops silent errors from a wrong file or renamed column.
- **Output → interpretation:** Shape is **(997, 9)**; the preview shows film reviews with ratings, summaries, dates and a sentiment label.
- **Action:** Proceed – the schema check passed.

---
# Part 1 · NLP – the language of customer reviews
**CRISP-DM focus:** business & data understanding (1.1) → data preparation (1.2) → modelling/analysis (1.3–1.4) → evaluation & reporting (1.5).
**Business question:** what do customers talk about, and which words and phrases separate happy from unhappy customers?

## 1.1 Data exploration
### 1.1.1 Structure, class balance and text length

                             value
    rows                     997.0
    columns                    9.0
    products                  40.0
    missing values             0.0
    duplicate review texts     0.0
    median words / review     67.0
    max words / review      2079.0
    
    === Rating distribution ===
            count  share_%
    rating                
    1          87      8.7
    2          48      4.8
    3          94      9.4
    4         188     18.9
    5         580     58.2
    
    === rating vs sentiment_label ===
    sentiment_label  negative  neutral  positive
    rating                                      
    1                      87        0         0
    2                      48        0         0
    3                       0       94         0
    4                       0        0       188
    5                       0        0       580
    
    === Review length (words) ===
    count     997.0
    mean      146.4
    std       216.1
    min         5.0
    25%        32.0
    50%        67.0
    75%       165.0
    max      2079.0
    Name: review_length_words, dtype: float64


- **What:** Summarises rows, missing values, duplicates and length; tabulates the rating distribution and cross-tabs `rating` against `sentiment_label`.
- **Why / relevance:** Class balance and word counts decide how we evaluate; the cross-tab reveals redundant (leaky) labels.
- **Output → interpretation:** **997 reviews, 40 products, no missing or duplicate text.** 5★ = 580 (58.2 %). `sentiment_label` maps exactly to rating (1–2★ negative, 3★ neutral, 4–5★ positive). Length is right-skewed: mean 146, median 67, max 2,079 words.
- **Action:** Keep all rows; exclude `sentiment_label` from predictors; judge models by macro-F1, not accuracy.

### 1.1.2 Rating and length plots


    
![png](Project_Documentation_files/Project_Documentation_16_0.png)
    


            count   mean  median
    rating                      
    1          87  202.1   110.0
    2          48  226.1   126.5
    3          94  195.5   117.5
    4         188  168.1    81.0
    5         580  116.4    49.0


- **What:** Plots the rating distribution, a log-scale length histogram and length by rating.
- **Why / relevance:** Shows skew and whether length relates to satisfaction.
- **Output → interpretation:** Unhappy customers write more: mean length is **202 words (1★), 226 (2★), 168 (4★) but only 116 (5★)**.
- **Action:** Keep long reviews (they carry the complaints) and use sub-linear TF-IDF in Part 3 so they do not dominate.

### 1.1.3 Text-quality audit – why text needs preprocessing

                                      reviews affected
    HTML entities (&quot; &#34; ...)                82
    HTML tags (<br />)                               0
    URLs (http / www)                                1
    Contractions (n't)                             383
    Digits                                         595
    ALL-CAPS words                                 400
    Very short (<10 words)                           1


- **What:** Counts reviews with HTML entities, tags, URLs, `n't` contractions, digits, ALL-CAPS and very short texts.
- **Why / relevance:** Specialised cleaning is needed because raw text is noisy; the audit tells us which rules are justified.
- **Output → interpretation:** **82** reviews have HTML entities, **383 (38 %)** contractions, **595** digits, **400** ALL-CAPS words, 1 URL, 0 tags.
- **Action:** Add HTML/URL removal, lowercasing, contraction expansion (so `don't` keeps its negation) and a stop-word list that keeps *not / no / nor*.

## 1.2 Tokenisation and transformation
### 1.2.1 Preprocessing pipeline `preprocess_text()`

    Stop-words: 195 (negations kept: ['no', 'nor', 'not'])


    ['not', 'like', 'kit', 'visit', 'not', 'work', 'battery', 'die']


- **What:** Builds the stop-word set (minus negations), lemmatiser and the 8-step pipeline: lowercase → remove URLs → remove punctuation → tokenise → alphabetic only → remove stop-words → lemmatise → return tokens (plus HTML cleanup and contraction expansion).
- **Why / relevance:** This is the lab's required function; the two extra rules are justified by the audit above.
- **Output → interpretation:** The test sentence becomes `['not','like','kit','visit','not','work','battery','die']`: noise gone, both negations kept, *batteries → battery*, *dying → die*.
- **Action:** Use this function for the whole corpus and for Part 3.

### 1.2.2 Stage-by-stage effect, and stemming vs lemmatisation

    RAW            : Not much to say here. Good value. Works as described. A little bigger than it needs to be, but does the job. 
    
    1. CLEANED     : not much to say here good value works as described a little bigger than it needs to be but does the job 
    
    2. TOKENS      : (22) ['not', 'much', 'to', 'say', 'here', 'good', 'value', 'works', 'as', 'described', 'a', 'little', 'bigger', 'than', 'it', 'needs', 'to', 'be', 'but', 'does', 'the', 'job'] 
    
    3. ALPHA ONLY  : (22) ['not', 'much', 'to', 'say', 'here', 'good', 'value', 'works', 'as', 'described', 'a', 'little', 'bigger', 'than', 'it', 'needs', 'to', 'be', 'but', 'does', 'the', 'job'] 
    
    4. NO STOPWORDS: (11) ['not', 'much', 'say', 'good', 'value', 'works', 'described', 'little', 'bigger', 'needs', 'job'] 
    
    5. LEMMATISED  : (11) ['not', 'much', 'say', 'good', 'value', 'work', 'describe', 'little', 'bigger', 'need', 'job']
    
             word stem (Porter) lemma (ours)
           movies          movi        movie
            loved          love         love
    disappointing    disappoint   disappoint
        batteries       batteri      battery
          working          work         work
           better        better       better
              was            wa           be
           bought        bought          buy
          playing          play         play
          quality       qualiti      quality
          studies         studi        study


- **What:** Prints one real review after each stage, then compares Porter stemming with our lemmatiser.
- **Why / relevance:** The brief asks us to experiment with how each step changes the text.
- **Output → interpretation:** The review shrinks from **22 tokens to 11** after stop-word removal; lemmas are real words (*works → work*). Stemming gives non-words (*batteries → batteri, quality → qualiti, was → wa*).
- **Action:** Choose **lemmatisation** – readable output for business reporting.

### 1.2.3 Apply to all reviews and measure the impact

    Raw words       : 145,935
    Tokens kept     : 73,603  (50% of raw words)
    Vocabulary      : 7,532 raw  ->  5,509 lemmas  (27% smaller)
    Empty reviews   : 0
    
    Mean tokens per review by rating:
    rating      1      2      3     4     5
    tokens  102.9  114.1  100.2  84.6  58.4





<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>review_text</th>
      <th>processed_text</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>This film is definitely not for anyone who is especially fond of the independent, delightfully manipulativ...</td>
      <td>film definitely not anyone especially fond independent delightfully manipulative clever boy brain child sa...</td>
    </tr>
    <tr>
      <th>1</th>
      <td>This movie was playing at Radio City Music Hall back in the days of the movie/stage show formt. It was als...</td>
      <td>movie play radio city music hall back day movie stage show formt also present huge radio city screen remem...</td>
    </tr>
    <tr>
      <th>2</th>
      <td>I would love to buy this movie as I have been to Hannibal Missouri and been to all the Mark Twain atractio...</td>
      <td>would love buy movie hannibal missouri mark twain atractions buy movie would real treat pan scan forget do...</td>
    </tr>
  </tbody>
</table>
</div>



- **What:** Creates `processed_tokens`, `processed_text` and `n_tokens`; compares raw vs processed words and vocabulary; shows raw vs processed side by side.
- **Why / relevance:** Validates the pipeline (no empty reviews, sensible reduction) before any analysis.
- **Output → interpretation:** **145,935 words → 73,603 tokens (50 % kept); vocabulary 7,532 → 5,509 lemmas (−27 %); 0 empty reviews.** Tokens per review fall with rating (1★ 103 … 5★ 58). Spot-checks keep the meaning.
- **Action:** Proceed with `processed_tokens` / `processed_text`.

## 1.3 Descriptive analysis and frequency statistics
### 1.3.1 Most common words, bigrams and trigrams


    
![png](Project_Documentation_files/Project_Documentation_31_0.png)
    


    Top 20 words  : not(2005), nook(1577), book(986), use(846), read(759), get(656), work(626), kindle(603), one(596), buy(595), screen(536), like(508), great(444), tablet(443), tv(427), mount(409), no(408), would(408), device(399), go(361)
    
    Top 20 bigrams: barnes noble(166), nook color(135), touch screen(100), battery life(98), sd card(89), work great(87), read book(82), nook hd(80), work well(71), could not(64), nook tablet(64), kindle fire(62), page turn(61), wall mount(57), not work(56), not use(55), would not(55), work fine(54), no problem(53), buy nook(52)
    
    Top 10 trigrams: nook simple touch(37), micro sd card(28), barnes noble nook(14), page turn button(12), not big deal(11), barnes noble store(11), sd card slot(10), adobe digital edition(10), tv wall mount(9), google play store(9)
    
    'not' = 2.7% of tokens; present in 58% of reviews


- **What:** Combines all tokens, counts words with `Counter`, builds bigrams/trigrams inside each review, and plots the top 20.
- **Why / relevance:** Frequencies reveal the topics and phrases customers use.
- **Output → interpretation:** Words: **not (2,005), nook (1,577), book, use, read, get, work, kindle**. Bigrams: **barnes noble (166), nook color (135), touch screen (100), battery life (98), sd card (89), work great (87)**. Trigrams: *nook simple touch, micro sd card, page turn button, not big deal*. Surprise: **“not” is the #1 token (2.7 %; in 58 % of reviews)** and is not always negative (*not big deal*, *no problem*).
- **Action:** Unigrams alone are ambiguous → compare classes and use bigrams (1.3.2).

### 1.3.2 Language patterns by sentiment


    
![png](Project_Documentation_files/Project_Documentation_34_0.png)
    



    
![png](Project_Documentation_files/Project_Documentation_34_1.png)
    


    Negative-leaning: route, truck, credit, frustrate, return, stop, customer, register, notebook, address, poor, useless, angry, moleskine, service
    Positive-leaning: hdmi, external, ink, lend, surf, stud, perfectly, capability, bluetooth, wi, magazine, daily, photo, range, ereaders
    
    [NEGATIVE] top bigrams: barnes noble(39), customer service(26), not work(25), credit card(21), would not(20), could not(19), read book(18), battery life(15)
    
    [NEUTRAL] top bigrams: nook color(24), touch screen(19), nook hd(17), battery life(16), barnes noble(15), could not(12), would not(12), work fine(11)
    
    [POSITIVE] top bigrams: barnes noble(112), nook color(98), work great(80), touch screen(69), sd card(68), battery life(67), work well(59), nook hd(59)


- **What:** Plots the top words of each sentiment class, then a log-odds ratio (negative vs positive) to find distinctive words; lists top bigrams per class.
- **Why / relevance:** Raw frequency is dominated by shared words (nook, book); log-odds isolates what differs between classes.
- **Output → interpretation:** Negative-leaning: **frustrate, return, poor, useless, angry, customer, service, credit, register**. Negative bigrams: **customer service (26), not work (25), credit card (21), would not (20), could not (19), battery life (15)**. Positive: **work great (80), work well (59), perfectly, capability**. Some distinctive words (*route, truck, hdmi, moleskine*) are product names, not emotions.
- **Action:** Treat product words as topics; use phrases (*not work, customer service*) as the reliable sentiment cues.

### 1.3.3 Domain lens – product families

    0972683275  n=218  mean rating=4.46 | mount, tv, not, wall, work, use, one
    1400532655  n=109  mean rating=3.81 | not, nook, read, book, color, use, get
    9983891212  n= 82  mean rating=4.74 | cable, work, hdmi, tv, price, not, camera
    140053271X  n= 71  mean rating=3.83 | not, nook, book, read, kindle, use, screen
    1400501466  n= 43  mean rating=3.95 | not, nook, tablet, use, book, read, get
    
    Share of reviews from the top-5 products: 52%


- **What:** Prints reviews, mean rating and top words for the 5 most-reviewed products.
- **Why / relevance:** The corpus mixes products, so sentiment may partly reflect product type.
- **Output → interpretation:** Top-5 products = 52 % of reviews. **TV wall mount 4.46★ (n=218), HDMI cable 4.74★ (82)** vs **e-readers 3.81★, 3.83★, 3.95★**.
- **Action:** Report sentiment per product family; accessories delight, devices disappoint.

## 1.4 Does preprocessing help a downstream classifier?




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>input</th>
      <th>accuracy</th>
      <th>acc_std</th>
      <th>macro_F1</th>
      <th>F1_std</th>
      <th>n_features</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>raw text (no cleaning)</td>
      <td>0.533</td>
      <td>0.030</td>
      <td>0.344</td>
      <td>0.019</td>
      <td>7901</td>
    </tr>
    <tr>
      <th>1</th>
      <td>raw text + English stop-word list</td>
      <td>0.542</td>
      <td>0.024</td>
      <td>0.349</td>
      <td>0.017</td>
      <td>7623</td>
    </tr>
    <tr>
      <th>2</th>
      <td>our preprocessed text (lemmas)</td>
      <td>0.559</td>
      <td>0.023</td>
      <td>0.370</td>
      <td>0.035</td>
      <td>5509</td>
    </tr>
  </tbody>
</table>
</div>



- **What:** 5-fold cross-validated TF-IDF + logistic regression on raw text, raw + stop-word list, and our lemmas.
- **Why / relevance:** The brief asks how preprocessing affects later classification.
- **Output → interpretation:** Accuracy **0.533 → 0.542 → 0.559**, macro-F1 **0.344 → 0.349 → 0.370**, features **7,901 → 5,509**. Fold std (0.02–0.035) is similar to the gains → a small, consistent but not conclusive improvement.
- **Action:** Keep the preprocessing: never worse, leaner, interpretable. Use `processed_text` as the Part 3 input.

## 1.5 Reporting insights

### Reflection (lab prompt)
*What do the most common words suggest about sentiment and product experience?* Customers mainly discuss **e-readers and accessories**. Praise is about things that simply work (*work great, work well*); complaints are about **support, returns/billing, reliability and battery life**. Because *not* is so frequent, phrases matter more than single words.

### ✅ Technical conclusion
* Raw text needed custom cleaning (82 HTML-entity reviews, 383 contractions); the pipeline removed 50 % of tokens and 27 % of vocabulary with no empty reviews.
* Negations were kept deliberately; lemmatisation was preferred to stemming for readability.
* Frequency analysis found 2 topic clusters (e-readers; TV/cable/SD accessories) and class-specific phrases via log-odds.
* Preprocessing gave a small gain in cross-validated macro-F1 (0.344 → 0.370), within noise but never worse.

### 💼 Business recommendations
1. **Build a complaint taxonomy** from the negative phrases: customer service, returns/refunds, credit-card billing, “not work”, battery life – and track their monthly counts.
2. **Prioritise the e-reader line** (3.8–3.95★ vs 4.5–4.7★ for accessories): fix reliability, battery and support experience first.
3. **Protect the strengths** customers praise: “works great / well”, easy installation, price.
4. **Use the cleaned lemma text** (negations kept) as input to sentiment classification – done in Part 3.
5. Caveat: frequency shows association, not cause; product mix confounds sentiment.

---
# Part 2 · Time series – review activity and ratings over time
**CRISP-DM focus:** data understanding (2.1) → data preparation (2.1.3, 2.2) → modelling (2.3–2.4) → evaluation (2.5–2.7).
**Business question:** is volume growing, is satisfaction improving, and what volume should we plan for?

## 2.1 Data overview
### 2.1.1 Convert timestamps and inspect the range

    Invalid timestamps: 0
    Timestamp == Unix-time date: True
    Earliest review: 2000-05-12 | Latest review: 2014-07-17 | Span: 14.2 years





<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>reviews</th>
      <th>avg_rating</th>
      <th>share_%</th>
    </tr>
    <tr>
      <th>timestamp</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>2000</th>
      <td>1</td>
      <td>2.00</td>
      <td>0.1</td>
    </tr>
    <tr>
      <th>2002</th>
      <td>1</td>
      <td>5.00</td>
      <td>0.1</td>
    </tr>
    <tr>
      <th>2005</th>
      <td>2</td>
      <td>1.00</td>
      <td>0.2</td>
    </tr>
    <tr>
      <th>2007</th>
      <td>1</td>
      <td>5.00</td>
      <td>0.1</td>
    </tr>
    <tr>
      <th>2008</th>
      <td>3</td>
      <td>4.00</td>
      <td>0.3</td>
    </tr>
    <tr>
      <th>2009</th>
      <td>9</td>
      <td>4.22</td>
      <td>0.9</td>
    </tr>
    <tr>
      <th>2010</th>
      <td>131</td>
      <td>3.91</td>
      <td>13.1</td>
    </tr>
    <tr>
      <th>2011</th>
      <td>164</td>
      <td>3.88</td>
      <td>16.4</td>
    </tr>
    <tr>
      <th>2012</th>
      <td>200</td>
      <td>4.14</td>
      <td>20.1</td>
    </tr>
    <tr>
      <th>2013</th>
      <td>325</td>
      <td>4.30</td>
      <td>32.6</td>
    </tr>
    <tr>
      <th>2014</th>
      <td>160</td>
      <td>4.25</td>
      <td>16.0</td>
    </tr>
  </tbody>
</table>
</div>



- **What:** Converts `timestamp` to datetime, sorts, checks it against the Unix time, prints the date range and reviews/ratings per year.
- **Why / relevance:** Time-series tools need a true datetime index.
- **Output → interpretation:** No invalid dates; dates match Unix time. **12-May-2000 → 17-Jul-2014 (14.2 years).** Reviews per year: 1–9 before 2010, then **131 (2010), 164, 200, 325 (2013), 160 (2014 H1)**. Mean rating **3.91 → 3.88 → 4.14 → 4.30 → 4.25**.
- **Action:** Aggregate monthly (daily data is too sparse).

### 2.1.2 Monthly resampling and gap check

    Monthly index: 2000-05 -> 2014-07 = 171 months
    Months with NO reviews: 103 (all before 2009-11)
    Every month from 2009-12 onward has >= 3 reviews
    Last review 2014-07-17 -> Jul-2014 is a PARTIAL month (17 of 31 days)



    
![png](Project_Documentation_files/Project_Documentation_49_1.png)
    


- **What:** Resamples to month-start frequency into `monthly_review_count` and `monthly_avg_rating`, counts empty months, checks whether the last month is complete, plots the history.
- **Why / relevance:** Models need a regular, gap-free series; missing months and partial periods create false trends.
- **Output → interpretation:** 171 months, **103 empty (all before Nov-2009)**; from Dec-2009 every month has ≥ 3 reviews. **Jul-2014 is partial (17 of 31 days).**
- **Action:** Pre-2010 cannot be modelled; drop the partial month.

### 2.1.3 Define the analysis window

    Window: 2010-01 -> 2014-06 (54 months) | missing months: 0
    Reviews in window: 967 (97.0% of all)
                   count  mean  std  min   25%   50%   75%   max
    monthly count   54.0  17.9  9.8  3.0  11.0  16.5  22.8  46.0





<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>count</th>
      <th>avg_rating</th>
    </tr>
    <tr>
      <th>busiest months</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>2012-12-01</th>
      <td>46.0</td>
      <td>4.11</td>
    </tr>
    <tr>
      <th>2013-02-01</th>
      <td>41.0</td>
      <td>4.12</td>
    </tr>
    <tr>
      <th>2014-01-01</th>
      <td>40.0</td>
      <td>4.50</td>
    </tr>
    <tr>
      <th>2013-11-01</th>
      <td>35.0</td>
      <td>4.34</td>
    </tr>
    <tr>
      <th>2013-01-01</th>
      <td>33.0</td>
      <td>4.58</td>
    </tr>
  </tbody>
</table>
</div>



- **What:** Slices to **Jan-2010 → Jun-2014** and describes the monthly counts.
- **Why / relevance:** A continuous, complete window gives ARIMA a valid regular series.
- **Output → interpretation:** **54 months, none missing, 967 reviews (97 %)**; mean 17.9, std 9.8, min 3, max 46. Busiest: **Dec-2012 (46), Feb-2013 (41), Jan-2014 (40)**.
- **Action:** Use this window; seasonal findings will be tentative (only 4.5 yearly cycles).

### 2.1.4 Sensitivity check – why not model the full history?

    Zero-review months in full series: 103 of 171 (60%)





<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>series</th>
      <th>months</th>
      <th>ADF p-value</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Full history, raw count</td>
      <td>171</td>
      <td>0.9100</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Full history, log1p(count)</td>
      <td>171</td>
      <td>0.7636</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Full history, diff(log1p)</td>
      <td>170</td>
      <td>0.0967</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Window (2010-2014), raw count</td>
      <td>54</td>
      <td>0.0069</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Window, diff(log count)</td>
      <td>53</td>
      <td>0.0003</td>
    </tr>
  </tbody>
</table>
</div>



- **What:** Runs ADF tests on the full 171-month series (zeros included, raw and `log1p`) and on the window.
- **Why / relevance:** Tests whether including the long empty period would be defensible.
- **Output → interpretation:** Full series: ADF p = **0.910** (raw), **0.764** (log1p), **0.097** (differenced) – never clearly stationary; 60 % of months are zero. Window: p = 0.007 raw, **0.0003** after differencing.
- **Action:** The empty history distorts the dynamics → model the window only; never impute ratings for empty months.

### 2.1.5 Trends: volume, rating and 3-month rolling average


    
![png](Project_Documentation_files/Project_Documentation_58_0.png)
    


    rating     1    2     3     4     5  avg_rating  reviews
    year                                                    
    2010    12.2  6.1   9.2  23.7  48.9        3.91      131
    2011    11.0  6.7  12.2  23.2  47.0        3.88      164
    2012     8.0  6.0  11.5  13.5  61.0        4.14      200
    2013     7.4  2.5   8.3  16.6  65.2        4.30      325
    2014     6.9  5.0   6.2  20.0  61.9        4.25      160


- **What:** Plots monthly volume (with rolling mean), monthly average rating, and rating vs its 3-month rolling average (plus a volume-weighted version); tabulates star mix per year.
- **Why / relevance:** Rolling averages smooth the noise of low-volume months (lab ask).
- **Output → interpretation:** **Volume:** ~5/month in early 2010 → a **step up after Nov-2012 (Dec-2012 spike of 46)** → 25–40 in 2013 → 12–15 by May–Jun 2014. **Rating:** dips to ≈3.6–3.9 in 2011–early 2012, then ≈4.2–4.4. **5★ share 48.9 % (2010) → 65.2 % (2013)**; 1–2★ share 18.3 % → 9.9 %.
- **Action:** Report rolling/weighted averages, not single months (Oct-2012 shows 3.0 on only 5 reviews).

## 2.2 Stationarity and transformations
*Why it matters: AR/MA/ARIMA models assume a stable mean and variance; non-stationary data gives spurious fits.*




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>series</th>
      <th>n</th>
      <th>ADF p-value</th>
      <th>KPSS p-value</th>
      <th>verdict</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>count (level)</td>
      <td>54</td>
      <td>0.0069</td>
      <td>0.0122</td>
      <td>inconclusive</td>
    </tr>
    <tr>
      <th>1</th>
      <td>log(count)</td>
      <td>54</td>
      <td>0.0045</td>
      <td>0.0110</td>
      <td>inconclusive</td>
    </tr>
    <tr>
      <th>2</th>
      <td>count, 1st difference</td>
      <td>53</td>
      <td>0.0001</td>
      <td>0.1000</td>
      <td>STATIONARY</td>
    </tr>
    <tr>
      <th>3</th>
      <td>log(count), 1st difference</td>
      <td>53</td>
      <td>0.0003</td>
      <td>0.1000</td>
      <td>STATIONARY</td>
    </tr>
    <tr>
      <th>4</th>
      <td>avg rating (level)</td>
      <td>54</td>
      <td>0.7587</td>
      <td>0.0165</td>
      <td>NON-stationary</td>
    </tr>
    <tr>
      <th>5</th>
      <td>avg rating, 1st difference</td>
      <td>53</td>
      <td>0.0000</td>
      <td>0.1000</td>
      <td>STATIONARY</td>
    </tr>
  </tbody>
</table>
</div>



- **What:** Defines an ADF + KPSS helper (opposite null hypotheses) and tests count, log, differenced and rating series.
- **Why / relevance:** Two tests give a more reliable verdict than one and set the differencing order `d`.
- **Output → interpretation:** Count and log(count) levels: ADF rejects a unit root (p ≈ 0.005) but KPSS rejects stationarity (p ≈ 0.01) → **inconclusive**. After **first differencing both tests agree: stationary** (ADF p = 0.0003, KPSS p ≥ 0.10). Rating level is **non-stationary** (ADF p = 0.76).
- **Action:** Use **log transform + d = 1**.


    
![png](Project_Documentation_files/Project_Documentation_63_0.png)
    


- **What:** Plots original, log, differenced and log-differenced counts.
- **Why / relevance:** Visual confirmation of the tests.
- **Output → interpretation:** Differencing removes the level shift; the Nov→Dec-2012 jump is the largest positive change.
- **Action:** Model log(count) with d = 1.

## 2.3 Decomposition and seasonality


    
![png](Project_Documentation_files/Project_Documentation_66_0.png)
    



    
![png](Project_Documentation_files/Project_Documentation_66_1.png)
    


    Seasonal index of review volume (1.00 = typical month):
    month   Jan  Feb   Mar   Apr   May   Jun  Jul   Aug   Sep   Oct   Nov   Dec
    index  1.19  1.2  1.03  0.97  0.96  0.84  1.1  0.88  0.83  0.48  0.98  1.53
    
    Trend: 11.3 reviews/month (Jul-2010) -> 25.3 (Dec-2013); peak 27.9 in May-2013
    Residual factor range: 0.50 – 1.72 | rating seasonal amplitude: 0.73 stars


- **What:** Decomposes volume (multiplicative) and rating (additive) with period 12.
- **Why / relevance:** Separates trend, repeating seasonality and noise to guide the model.
- **Output → interpretation:** Trend: **11.3 → 25.3 reviews/month** (peak 27.9, May-2013). Seasonal index: **Dec 1.53, Feb 1.20, Jan 1.19** vs **Oct 0.48**. Residual factor 0.50–1.72 (still volatile). Rating seasonality (0.73 stars) is mostly noise.
- **Action:** Volume has growth + a plausible holiday peak, but 4.5 cycles are too few to trust → no seasonal ARIMA; benchmark a seasonal-naïve forecast instead.

## 2.4 Model identification and selection
### 2.4.1 ACF / PACF


    
![png](Project_Documentation_files/Project_Documentation_69_0.png)
    


- **What:** Plots ACF and PACF of log(count) in levels and after differencing.
- **Why / relevance:** PACF cut-off suggests AR order, ACF cut-off suggests MA order.
- **Output → interpretation:** Levels: ACF decays slowly (lag-1 ≈ 0.63), PACF spikes at lag 1 → unit-root/AR(1) behaviour. Differenced: lag-1 ACF and PACF ≈ −0.29, nothing else significant, **no spike at lag 12**.
- **Action:** Candidates: low-order ARIMA(1,1,1) / (0,1,1); no seasonal terms.

### 2.4.2 Search AR, MA, ARMA (d=0) and ARIMA (d=1) models

    Train: 2010-01 -> 2013-06 (42 m) | Test: 2013-07 -> 2014-06 (12 m)


    
    Best 4 per differencing order, ranked by AIC (AIC is only comparable WITHIN the same d):
     d family     order   AIC   BIC   MAE  RMSE
     0     AR (1, 0, 0) 65.24 70.45 10.98 13.39
     0     MA (0, 0, 2) 65.96 72.91 11.04 13.59
     0     AR (2, 0, 0) 66.90 73.85 10.61 13.07
     0   ARMA (1, 0, 1) 66.95 73.90 10.61 13.07
     1  ARIMA (1, 1, 1) 64.78 69.92  6.59  8.27
     1  ARIMA (0, 1, 1) 64.99 68.42  6.22  7.75
     1  ARIMA (0, 1, 3) 65.06 71.91  6.84  8.39
     1  ARIMA (2, 1, 3) 65.09 75.37  6.78  8.10
    
    Best model of each family (by AIC):
           family     order   AIC   MAE  RMSE
               AR (1, 0, 0) 65.24 10.98 13.39
            ARIMA (1, 1, 1) 64.78  6.59  8.27
             ARMA (1, 0, 1) 66.95 10.61 13.07
               MA (0, 0, 2) 65.96 11.04 13.59
    constant only (0, 0, 0) 82.59 11.89 13.95
    
    Selected order (d=1 from stationarity tests, p/q lowest AIC): (1, 1, 1)


- **What:** Splits chronologically (train Jan-2010–Jun-2013, test last 12 months), fits p,q ∈ 0..3 for d = 0 and d = 1 on log(count), and reports AIC, BIC, MAE, RMSE by family.
- **Why / relevance:** A systematic grid is objective; AIC is only comparable within the same `d`, so d is fixed by the stationarity tests and p,q by AIC.
- **Output → interpretation:** Best **d = 0** model: AR(1,0,0), AIC 65.2, hold-out RMSE **13.4**. Best **d = 1** models: **ARIMA(1,1,1) AIC 64.8 (RMSE 8.3)**, (0,1,1) AIC 65.0 (RMSE 7.8). Differencing cuts hold-out error by ~40 %.
- **Action:** Select **ARIMA(1,1,1)** (lowest AIC at d = 1); (0,1,1) is the simpler near-tie.

## 2.5 Forecasting and diagnostics
### 2.5.1 Hold-out forecast vs baselines

                                 MAE   RMSE  MAPE_%
    ARIMA(0, 1, 1)              6.22   7.75   28.19
    Naive (last value)          6.33   7.90   27.85
    Mean of last 12 months      6.38   7.96   27.73
    ARIMA(1, 1, 1) [selected]   6.59   8.27   27.52
    ARIMA(0, 1, 3)              6.84   8.39   28.40
    Seasonal naive (t-12)      11.25  12.86   49.55
    AR(1, 0, 0) (d=0)          10.98  13.39   38.50



    
![png](Project_Documentation_files/Project_Documentation_75_1.png)
    


- **What:** Forecasts the 12 test months with the top ARIMA models, the best d = 0 model and naïve baselines; plots forecast vs actual.
- **Why / relevance:** A model must beat trivial forecasts on unseen data.
- **Output → interpretation:** RMSE: ARIMA(0,1,1) **7.75**, naïve **7.90**, 12-month mean 7.96, **ARIMA(1,1,1) 8.27**, ARIMA(0,1,3) 8.39, seasonal-naïve 12.86, AR(1) d=0 13.39. MAPE ≈ 28 %. **No ARIMA clearly beats the naïve forecast.**
- **Action:** Treat forecasts as planning ranges; error is about ±8 reviews/month.

### 2.5.2 Residual diagnostics


    
![png](Project_Documentation_files/Project_Documentation_78_0.png)
    


    Ljung-Box (H0: residuals are white noise):
        lb_stat  lb_pvalue
    6     4.742      0.577
    12    9.167      0.689
    
    Shapiro-Wilk normality p = 0.103 | ADF p on residuals = 0.0000
    Residual mean = 0.123, std = 0.486 (log scale)


- **What:** Plots residual diagnostics and runs Ljung-Box, Shapiro-Wilk and ADF on the residuals of ARIMA(1,1,1).
- **Why / relevance:** Confirms the model captured all structure (lab: residual plots + stationarity tests).
- **Output → interpretation:** **Ljung-Box p = 0.58 (lag 6), 0.69 (lag 12)** → white noise. Shapiro p = 0.10 → roughly normal. Residual ADF p ≈ 0 → stationary.
- **Action:** The model is statistically adequate; the limited accuracy is random monthly variation.

## 2.6 Forward forecast (next 12 months)

                forecast  lower_95  upper_95
    month                                   
    2014-07-01      17.6       7.1      43.4
    2014-08-01      19.0       6.6      55.0
    2014-09-01      19.7       6.3      61.4
    2014-10-01      20.0       6.1      65.4
    2014-11-01      20.2       5.9      68.4
    2014-12-01      20.2       5.8      70.8
    2015-01-01      20.3       5.6      73.0
    2015-02-01      20.3       5.5      75.2
    2015-03-01      20.3       5.3      77.3
    2015-04-01      20.3       5.2      79.3
    2015-05-01      20.3       5.1      81.4
    2015-06-01      20.3       4.9      83.5



    
![png](Project_Documentation_files/Project_Documentation_81_1.png)
    


- **What:** Refits ARIMA(1,1,1) on all 54 months and forecasts Jul-2014 → Jun-2015 with 95 % intervals.
- **Why / relevance:** Final planning estimate using all data.
- **Output → interpretation:** Point forecast **17.6 (Jul-2014) → ≈ 20.3** per month, flat after ~6 months; the 95 % interval widens from **7–43 to 5–84**.
- **Action:** Plan for roughly 15–25 reviews/month with capacity for 40+.

## 2.7 Reflection, technical conclusion and business recommendations
**Lab reflection:** differencing order matters most (d = 1 cuts hold-out RMSE from 13.4 to ≈ 8); adding more AR/MA terms gives no gain; seasonal terms were not justified. **Future improvements:** longer regular history, seasonal ARIMA/ETS once ≥ 3 full years exist, external regressors (launches, promotions), count models (Poisson / negative binomial), and treating Dec-2012 as an intervention.

### ✅ Technical conclusion
* Monthly series (54 months, Jan-2010–Jun-2014) built after rejecting the sparse pre-2010 history (60 % zero months; ADF p = 0.91 on the full series).
* Volume is non-stationary/inconclusive in levels and stationary after one difference → **ARIMA(1,1,1) on log(count)**.
* Decomposition: trend 11 → 25 reviews/month; December–February peak (index up to 1.53), October trough (0.48) – tentative.
* Residuals are white noise (Ljung-Box p = 0.58/0.69), but hold-out RMSE (≈ 8; MAPE ≈ 28 %) is no better than a naïve forecast.

### 💼 Business recommendations
1. **Capacity planning:** expect ~15–25 reviews/month, keep surge capacity for 40+ (Dec–Feb); use the 95 % band, not the point forecast.
2. **KPI reporting:** use 3-month rolling or volume-weighted ratings (average rating rose 3.9 → 4.3; 5★ share 49 % → 65 %); ignore single low-volume months.
3. **Investigate the Dec-2012 step change** (launch, promotion?) – it drives the level shift and forecast uncertainty.
4. **Refresh monthly** and track forecast error; upgrade to seasonal/regression models once more history exists.

---
# Part 3 · Neural network – predicting the star rating from text
**CRISP-DM focus:** data preparation (3.1) → modelling (3.2–3.6) → evaluation (3.4, 3.7–3.9).
**Business question:** can a model read a review and predict its 1–5★ rating, to triage incoming feedback?

## 3.1 Data preparation
### 3.1.1 Define X / y and split

           train  validation  test
    1★        60          10    17
    2★        32           6    10
    3★        64          11    19
    4★       127          23    38
    5★       394          70   116
    TOTAL    677         120   200
    
    Class share – train: [0.089, 0.047, 0.095, 0.188, 0.582] | test: [0.085, 0.05, 0.095, 0.19, 0.58]


- **What:** Uses the lemmatised `processed_text` from Part 1 as X and `rating − 1` (classes 0–4) as y; stratified 80/20 train-test split, then 15 % of train as validation.
- **Why / relevance:** Keras needs classes from 0; validation data lets us tune without touching the test set; stratification keeps the imbalance in every split. `sentiment_label` is excluded (leakage).
- **Output → interpretation:** **677 train / 120 validation / 200 test.** Class shares match (5★ ≈ 58 %). The test set has only **17 1★, 10 2★, 19 3★** reviews.
- **Action:** Proceed; metrics for 2★/3★ will be noisy.

### 3.1.2 How many TF-IDF features to keep?




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>max_features</th>
      <th>features_kept</th>
      <th>val_accuracy</th>
      <th>val_macro_F1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>500</td>
      <td>500</td>
      <td>0.542</td>
      <td>0.357</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1000</td>
      <td>1000</td>
      <td>0.558</td>
      <td>0.383</td>
    </tr>
    <tr>
      <th>2</th>
      <td>2000</td>
      <td>2000</td>
      <td>0.533</td>
      <td>0.313</td>
    </tr>
    <tr>
      <th>3</th>
      <td>5000</td>
      <td>5000</td>
      <td>0.583</td>
      <td>0.330</td>
    </tr>
    <tr>
      <th>4</th>
      <td>10000</td>
      <td>7274</td>
      <td>0.575</td>
      <td>0.326</td>
    </tr>
  </tbody>
</table>
</div>



- **What:** Fits TF-IDF with 500–10,000 features and scores a quick logistic regression on the validation set.
- **Why / relevance:** Answers the skeleton question with evidence.
- **Output → interpretation:** Validation macro-F1 is 0.31–0.38 for every size with no trend (1,000: 0.383; 5,000: 0.330); accuracy is highest at 5,000 (0.583). On 120 reviews these gaps are noise.
- **Action:** Keep **5,000 unigram+bigram features** (retains phrases like *customer service*); smaller sets are an option.

### 3.1.3 TF-IDF matrices, one-hot targets, class weights

    Train: (677, 5000) | Val: (120, 5000) | Test: (200, 5000) | sparsity 98.7%
    
    Features marking 1★: ['not', 'return', 'customer', 'device', 'try', 'unless', 'service', 'customer service', 'not work', 'barnes', 'barnes noble', 'even', 'anything', 'hour', 'buy']
    Features marking 5★: ['great', 'tv', 'mount', 'easy', 'price', 'need', 'work great', 'wall', 'love', 'hdmi', 'install', 'work', 'perfectly', 'easy install', 'perfect']
    
    Class weights: {'1★': 2.26, '2★': 4.23, '3★': 2.12, '4★': 1.07, '5★': 0.34}


- **What:** Fits `TfidfVectorizer` on the training set only (5,000 features, 1–2-grams, `min_df=2`, sub-linear TF), converts to dense float32, one-hot encodes targets and computes balanced class weights.
- **Why / relevance:** Neural networks need numeric input; fitting on train avoids leakage; TF-IDF rows are already L2-scaled (the lab's scaling step); weights counter the 5★ dominance.
- **Output → interpretation:** Matrices 677×5000 / 120×5000 / 200×5000, **98.7 % zeros**. Features for 1★: *not, return, customer service, not work, barnes noble*; for 5★: *great, easy, price, work great, perfectly, easy install*. Class weights **0.34 (5★) … 4.23 (2★)**.
- **Action:** The features match the Part 1 findings. Use the class weights in training.

## 3.2 Baselines




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>model</th>
      <th>accuracy</th>
      <th>macro_F1</th>
      <th>weighted_F1</th>
      <th>MAE (stars)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Majority class (always 5★)</td>
      <td>0.583</td>
      <td>0.147</td>
      <td>0.430</td>
      <td>0.858</td>
    </tr>
    <tr>
      <th>1</th>
      <td>TF-IDF + Logistic Regression</td>
      <td>0.583</td>
      <td>0.330</td>
      <td>0.556</td>
      <td>0.775</td>
    </tr>
  </tbody>
</table>
</div>



- **What:** Fits a majority-class dummy and a class-weighted logistic regression; scores validation accuracy, macro-F1 and MAE (stars).
- **Why / relevance:** A neural network is only useful if it beats simple alternatives.
- **Output → interpretation:** Majority: accuracy 0.583 but **macro-F1 0.147**. Logistic regression: accuracy 0.583, **macro-F1 0.330**, MAE 0.78.
- **Action:** Judge models on macro-F1 and MAE, not accuracy.

## 3.3 Model architecture and training
### 3.3.1 Build the MLP


<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold">Model: "functional"</span>
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃<span style="font-weight: bold"> Layer (type)                    </span>┃<span style="font-weight: bold"> Output Shape           </span>┃<span style="font-weight: bold">       Param # </span>┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ tfidf_input (<span style="color: #0087ff; text-decoration-color: #0087ff">InputLayer</span>)        │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">5000</span>)           │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ hidden_1 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">256</span>)            │     <span style="color: #00af00; text-decoration-color: #00af00">1,280,256</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_1 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dropout</span>)             │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">256</span>)            │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ hidden_2 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">64</span>)             │        <span style="color: #00af00; text-decoration-color: #00af00">16,448</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_2 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dropout</span>)             │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">64</span>)             │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ rating_probs (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)            │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">5</span>)              │           <span style="color: #00af00; text-decoration-color: #00af00">325</span> │
└─────────────────────────────────┴────────────────────────┴───────────────┘
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold"> Total params: </span><span style="color: #00af00; text-decoration-color: #00af00">1,297,029</span> (4.95 MB)
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold"> Trainable params: </span><span style="color: #00af00; text-decoration-color: #00af00">1,297,029</span> (4.95 MB)
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold"> Non-trainable params: </span><span style="color: #00af00; text-decoration-color: #00af00">0</span> (0.00 B)
</pre>



- **What:** `build_mlp()` creates Input(5000) → Dense(256) → Dropout → Dense(64) → Dropout → Dense(5, softmax) with L2; compiled with Adam and categorical cross-entropy. `make_callbacks()` adds early stopping and learning-rate reduction.
- **Why / relevance:** Input, hidden and multi-class output layers as required; dropout + L2 fight over-fitting.
- **Output → interpretation:** About **1.3 million parameters** for 677 training reviews (≈ 1,900 per example).
- **Action:** Expect over-fitting → early stopping.

### 3.3.2 Train and monitor loss / accuracy

    Trained 12 epochs; best epoch (lowest val-loss) = 7
    At best epoch: train acc 0.917 | val acc 0.550 | val loss 1.219



    
![png](Project_Documentation_files/Project_Documentation_101_1.png)
    


- **What:** Trains up to 60 epochs with class weights and callbacks; plots train vs validation loss and accuracy.
- **Why / relevance:** Learning curves show under- or over-fitting (lab: monitor loss and accuracy).
- **Output → interpretation:** Stopped after 12 epochs, **best epoch 7**: **train accuracy 0.92 vs validation 0.55**; validation loss bottoms at 1.22 then rises → strong over-fitting.
- **Action:** Best-epoch weights are restored automatically.

## 3.4 Evaluation and interpretation

    Test loss = 1.222 | Test accuracy = 0.525
    
                  precision    recall  f1-score   support
    
              1★      0.368     0.412     0.389        17
              2★      0.000     0.000     0.000        10
              3★      0.267     0.211     0.235        19
              4★      0.227     0.132     0.167        38
              5★      0.640     0.767     0.698       116
    
        accuracy                          0.525       200
       macro avg      0.301     0.304     0.298       200
    weighted avg      0.471     0.525     0.492       200
    



    
![png](Project_Documentation_files/Project_Documentation_104_1.png)
    


    Within ±1 star: 80.0% | 3-class sentiment accuracy: 76.5% | MAE: 0.83 stars


- **What:** Scores the held-out test set; prints a classification report, count and row-normalised confusion matrices, ±1-star accuracy, 3-class sentiment accuracy and MAE.
- **Why / relevance:** Per-class results show which ratings the model can separate.
- **Output → interpretation:** Test accuracy **0.525**, macro-F1 **0.298**. F1: **5★ 0.70** (recall 0.77), **1★ 0.39**, 3★ 0.24, 4★ 0.17, **2★ 0.00**. **80 %** of predictions are within ±1 star; **76.5 %** correct as negative/neutral/positive; MAE 0.83.
- **Action:** The model finds the extremes but confuses neighbouring middle ratings.

## 3.5 Optimisation – hyper-parameters, activation, regularisation

                                               config  epochs  val_loss  val_acc  val_macro_F1     sec
    0                                 B wider 512-128      10     1.239    0.583         0.336   9.040
    1                                F higher lr 3e-3       8     1.244    0.558         0.300   3.555
    2                            J stronger L2 = 1e-3      12     1.416    0.567         0.295   7.699
    3  A baseline 256-64, relu, do=.5, lr=1e-3, bs=32      12     1.219    0.550         0.291   5.421
    4                              E lower dropout .3      10     1.240    0.550         0.289   6.720
    5                              C single layer 128      18     1.200    0.567         0.288   6.671
    6                               I tanh activation      10     1.243    0.533         0.284   7.368
    7                                 H batch size 64      16     1.249    0.558         0.278   5.973
    8                          G lower lr 3e-4, bs=16      19     1.209    0.558         0.276  12.501
    9                       D smaller 64, dropout .45      42     1.195    0.567         0.275   8.829
    
    Selected on validation macro-F1: B wider 512-128


- **What:** Trains 10 variants (width, depth, dropout, learning rate, batch size, tanh vs relu, stronger L2) and ranks them by validation macro-F1.
- **Why / relevance:** The lab asks for experiments with these settings; choosing on validation keeps the test set clean.
- **Output → interpretation:** Validation macro-F1 spans only **0.275–0.336** (best: **B wider 512-128**; baseline A 0.291). With a 120-review validation set (6–11 reviews in small classes) the ranking is mostly noise.
- **Action:** Pick B as pre-declared and test it once.

    Tuned model [B wider 512-128] – TEST set
                  precision    recall  f1-score   support
    
              1★      0.471     0.471     0.471        17
              2★      0.091     0.100     0.095        10
              3★      0.000     0.000     0.000        19
              4★      0.282     0.289     0.286        38
              5★      0.674     0.750     0.710       116
    
        accuracy                          0.535       200
       macro avg      0.304     0.322     0.312       200
    weighted avg      0.489     0.535     0.511       200
    


- **What:** Evaluates the selected model on the test set.
- **Why / relevance:** Checks whether the validation winner generalises.
- **Output → interpretation:** Accuracy **0.535**, macro-F1 **0.312** (initial 0.298): 1★ F1 0.47, 4★ 0.29, 5★ 0.71, but 2★ 0.10 and 3★ 0.00.
- **Action:** Tuning gives at most a small gain; the limit is data volume, not hyper-parameters.

## 3.6 Framework exploration and model comparison

    scikit-learn MLP stopped after 14 iterations
    PyTorch is not installed here -> PyTorch run skipped (pip install torch, then re-run this cell).





<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>accuracy</th>
      <th>macro_F1</th>
      <th>weighted_F1</th>
      <th>MAE (stars)</th>
    </tr>
    <tr>
      <th>model</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Majority class</th>
      <td>0.580</td>
      <td>0.147</td>
      <td>0.426</td>
      <td>0.870</td>
    </tr>
    <tr>
      <th>TF-IDF + Logistic Regression</th>
      <td>0.575</td>
      <td>0.369</td>
      <td>0.566</td>
      <td>0.695</td>
    </tr>
    <tr>
      <th>Keras MLP (initial)</th>
      <td>0.525</td>
      <td>0.298</td>
      <td>0.492</td>
      <td>0.835</td>
    </tr>
    <tr>
      <th>Keras MLP (tuned: B)</th>
      <td>0.535</td>
      <td>0.312</td>
      <td>0.511</td>
      <td>0.780</td>
    </tr>
    <tr>
      <th>scikit-learn MLP</th>
      <td>0.535</td>
      <td>0.256</td>
      <td>0.481</td>
      <td>0.825</td>
    </tr>
  </tbody>
</table>
</div>



- **What:** Trains the same MLP in scikit-learn (with over-sampling, as it has no class weights) and in PyTorch (guarded cell), then tabulates all models on the test set.
- **Why / relevance:** The lab asks to compare frameworks if possible and to place the network against baselines.
- **Output → interpretation:** Test macro-F1: majority **0.147**, **logistic regression 0.369** (MAE 0.70), Keras initial 0.298, **Keras tuned 0.312**, scikit-learn MLP 0.256. PyTorch is **not installed here, so it was skipped (code included, not executed)**. Frameworks differ in effort (scikit-learn shortest; Keras has callbacks and class weights; PyTorch needs a manual loop) but not in accuracy.
- **Action:** Result is data-limited, not framework-limited; the simple linear model is the strongest.

## 3.7 Extension – add the review summary




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>accuracy</th>
      <th>macro_F1</th>
      <th>weighted_F1</th>
      <th>MAE (stars)</th>
    </tr>
    <tr>
      <th>model</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>LogReg – review text only</th>
      <td>0.575</td>
      <td>0.369</td>
      <td>0.566</td>
      <td>0.695</td>
    </tr>
    <tr>
      <th>LogReg – summary + text</th>
      <td>0.595</td>
      <td>0.374</td>
      <td>0.572</td>
      <td>0.620</td>
    </tr>
    <tr>
      <th>Keras (tuned) – text only</th>
      <td>0.535</td>
      <td>0.312</td>
      <td>0.511</td>
      <td>0.780</td>
    </tr>
    <tr>
      <th>Keras (tuned) – summary + text</th>
      <td>0.550</td>
      <td>0.334</td>
      <td>0.532</td>
      <td>0.725</td>
    </tr>
  </tbody>
</table>
</div>



- **What:** Repeats logistic regression and the tuned Keras model with `review_summary + review_text`.
- **Why / relevance:** The headline is a concentrated sentiment statement by the same customer.
- **Output → interpretation:** Logistic regression: accuracy 0.575 → **0.595**, MAE 0.70 → **0.62**. Keras: macro-F1 0.312 → **0.334**, MAE 0.78 → 0.73. Small but consistent gains.
- **Action:** Include the summary field in future models.

## 3.8 Error analysis

    Distribution of |predicted - actual| stars:
    gap        0   1   2   3  4
    reviews  107  58  15  12  8
    
    Most confident wrong predictions (gap >= 3):
     actual 2★ -> predicted 5★ (confidence 0.68) | Mixed up the review to show how the Nook changed with Updates within 12 hours of opening the box.Opened the Nook packaging with great anticipation. The instruction set is barely nuts and bolts but it...
     actual 2★ -> predicted 5★ (confidence 0.62) | This film is definitely not for anyone who is especially fond of the independent, delightfully manipulative and clever boy who was the brain child of Samuel Clemens's classic.As one example, the book...
     actual 2★ -> predicted 5★ (confidence 0.49) | The device physically, is relatively good for the money. There are many reviews on YouTube and other places that address that point. The problem with the B&N; system is the fact that you must enter a...
     actual 1★ -> predicted 5★ (confidence 0.49) | Mounting a 42 inch LG TV weighing 33 poundsPROLess expensivePrevious purchase of VideoSecu productAppeared solid and strongHad tilt and various adjustmentsMount on single studCONSagging..this is amazi...


- **What:** Tabulates absolute star errors on the test set and prints the most confident large mistakes.
- **Why / relevance:** Reading failures shows why the model errs.
- **Output → interpretation:** **107 of 200 exact (53.5 %), 58 off by 1, 15 by 2, 20 (10 %) off by ≥ 3.** The worst misses are mixed or long reviews that start positively (*“opened the Nook with great anticipation…”*) and list pros before cons.
- **Action:** A bag-of-words model cannot follow “praise … but …” structure; route low-confidence predictions to people.

## 3.9 Reflection, technical conclusion and business recommendations
**Lab reflection:** the model predicts **5★ well and 1★ moderately**; **2★, 3★ and 4★ are hard** – few examples and hedged language that overlaps neighbouring ratings.

### ✅ Technical conclusion
* TF-IDF (5,000 uni+bigram features from the Part 1 lemmas, fitted on train only) → MLP 256-64 with dropout, L2, class weights, early stopping, ReduceLROnPlateau.
* Strong over-fitting (train 0.92 vs validation 0.55); test accuracy 0.525 (initial) / 0.535 (tuned) is **no better than the 0.58 majority baseline**, but **macro-F1 doubles (0.15 → 0.30–0.31)**.
* Tuning ten settings moved validation macro-F1 only between 0.28 and 0.34 (noise); scikit-learn MLP is similar; logistic regression is **better** (macro-F1 0.369, MAE 0.70).
* 80 % of predictions are within one star; 76.5 % are correct as negative/neutral/positive.

### 💼 Business recommendations
1. **Use automatic scoring for coarse triage** (negative vs positive, flag likely 1★), **not exact star prediction.**
2. **Deploy the simpler logistic regression first** – equal or better, cheaper and explainable; revisit neural networks with more data.
3. **Send low-confidence and mixed reviews to humans** (10 % of errors are ≥ 3 stars off).
4. **Collect more labelled 2★/3★ reviews** and keep `review_summary` as an input.
5. **Next modelling steps:** ordinal/3-class target, cross-validation, pretrained language models (only after the baselines are solid).

---
# Overall conclusion
| Model | Key result | Recommendation |
|---|---|---|
| **NLP** | Complaints centre on customer service, returns, billing, “not work”, battery life; praise on “works great”. E-readers 3.8–3.95★ vs accessories 4.5–4.7★. Preprocessing: −50 % tokens, −27 % vocabulary, macro-F1 +0.03. | Track complaint themes; fix e-reader reliability and support first. |
| **Time series** | Volume ≈ 11 → 25/month with a Dec-2012 step; rating 3.9 → 4.3; Dec–Feb peak. ARIMA(1,1,1) residuals are white noise but accuracy ≈ naïve (RMSE ≈ 8). | Plan for 15–25/month with 40+ surge; report rolling averages. |
| **Neural network** | Macro-F1 0.30–0.31 (majority 0.15; logistic regression 0.37); good at 5★/1★, weak at 2–4★. | Use for coarse triage; start with logistic regression; add data and language models. |

**Limitations:** ~1k reviews, mixed products, short usable time series (54 months), very small minority classes in the test set, single random split, PyTorch not executed. Results are directional and should be revalidated on more data. *Deployment (CRISP-DM) is out of scope for this lab.*

---
# Appendix – Lab requirements coverage check
Checked against the instruction document and the skeleton notebook (`C09_M08`). ✅ = done · ⚠️ = partly.

| Lab ask | Where |
|---|---|
| **Overall:** context & goals; data and scenario setup | Intro cell; Part 0 |
| **NLP 1** explore size, category distribution, word counts; why text needs preprocessing | 1.1.1–1.1.3 ✅ |
| **NLP 2** experiment with tokenisation, stop-words, lemmatisation/stemming; effect on classification | 1.2.2, 1.4 ✅ |
| **NLP 3** common words, bigrams, trigrams; differences by category/domain | 1.3.1–1.3.3 ✅ |
| **NLP 4** summarise preprocessing effects, takeaways, link to purpose | 1.2.3, 1.5 ✅ |
| NLP skeleton: imports, NLTK, load, shape/value counts/preview, `stop_words`, `lemmatizer`, 8-step `preprocess_text`, `processed_tokens`, combined token list, `Counter`, bigrams, plots, reflection | 0.1–0.3, 1.1–1.3, 1.5 ✅ |
| **TS 1** load, range, frequency, missing data; plot trends/seasonality/outliers | 2.1.1–2.1.5 ✅ |
| **TS 2** why stationarity; differencing / log | 2.2 ✅ |
| **TS 3** decomposition into trend / seasonal / residual | 2.3 ✅ |
| **TS 4** ACF/PACF; AR, MA, ARMA, ARIMA; residual plots and stationarity tests | 2.4, 2.5.2 ✅ |
| **TS 5** forecast vs actual; effect of differencing order; improvements | 2.5.1, 2.6, 2.7 ✅ |
| TS skeleton: datetime, min/max, `monthly_review_count`, `monthly_avg_rating`, volume + rating plots, 3-month rolling average on the same figure, reflection | 2.1.1–2.1.5, 2.7 ✅ |
| **NN 1** train/test split; scaling | 3.1 ✅ (TF-IDF is L2-normalised; no numeric features) |
| **NN 2** MLP with chosen layers/neurons; monitor loss & accuracy | 3.3 ✅ |
| **NN 3** implement in more than one framework (Keras / PyTorch) | 3.6 ⚠️ Keras + scikit-learn executed; PyTorch code included, **not executed** (not installed) |
| **NN 4** accuracy, confusion matrix, classification report | 3.4 ✅ |
| **NN 5** hyper-parameters, activation functions, dropout/regularisation; advanced architectures if time | 3.5 ✅ (advanced architectures listed as next steps) |
| NN skeleton: X/y, TF-IDF feature count, stratified split, one-hot, build/compile, train + history, evaluate, predict, report + confusion matrix, reflection | 3.1–3.4, 3.9 ✅ |
| **Ideas adopted from the second notebook** | schema check (0.3), faceted words-by-sentiment plot (1.3.2), raw-vs-processed table (1.2.3), full-series zero-inclusive sensitivity test (2.1.4), AIC/BIC + hold-out MAE/RMSE table (2.4.2), 12-month forecast (2.6), `ReduceLROnPlateau` and small-network experiment (3.3, 3.5), Part 1 preprocessing feeding the Part 3 TF-IDF (3.1), technical + business conclusions per part |
