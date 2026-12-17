# Presentation script (5-minute version)

## 1. Title (0:15)

Hi, I’m Brij. I’m really interested in finance, and I’ve done a few smaller stock projects before, so I wanted to do another project understanding stocks. I used a small neural net to estimate how stocks move together, and looked at the parts that matter when you train it.

## 2. The problem (0:40)

If someone wants the least risky mix of stocks for stability, you need the covariance matrix, how every pair of stocks moves together, and the formula inverts it. The usual estimate is just the sample covariance of past returns. This plot is what happens as the number of stocks approaches the number of days of data. At the point where they’re equal, the portfolio’s risk goes to about 100% a year. It’s the same spike as double descent. The flat lines are shrinkage methods that help clean the estimate.

## 3. The method (0:50)

The noise mostly lives in the eigenvalues, so the standard fix keeps the eigenvectors and only adjusts the eigenvalues. Ledoit and Wolf derived the best way to do that from theory, and that’s the baseline. My method is that I let a tiny neural net of about 1,200 parameters adjust each eigenvalue, and I train it directly on how risky the portfolio turns out next month. The data is 109 S&P 500 stocks since 2005: I train on 2006 to 2016, tune on 2017 to 2019, and test once on 2020 onward.

## 4. Question 1: does it beat the standard method? (0:40)

First question: does it work? And the answer is yes. On the test years it has the lowest risk of anything I tried, about 2% lower than Ledoit–Wolf, and it wins in about four months out of five. Two percent sounds small, but Ledoit–Wolf is close to optimal in theory, so it’s a hard baseline to beat.

## 5. Question 2: does the optimizer matter? (1:00)

Second question: does the optimizer matter? Each line is a different training method, and the x-axis is the learning rate, which is basically how big a step it takes each update. Adam does best with small steps, around a thousandth. SGD needs steps near 1, way bigger than anything we used in class. My guess was that the loss is just a small number, so its gradients are small too. To test it I multiplied the loss by 100 and by a hundredth: SGD’s best step size moved by exactly that factor, and Adam’s didn’t move at all. So the big step size was just about units. Once tuned, every method lands in the same place.

## 6. Question 3: do size and initialization matter? (1:00)

The last question is the one that surprised me. In class, width, depth and initialization were a big deal, and deep nets can land in different local minima. Here, nothing changed. Nine network sizes, different seeds, zero or random starts, all within a few hundredths of a percent. And it’s not just the same score. I checked whether they learn the same function, and they do: they agree with each other about twice as closely as any of them agrees with Ledoit–Wolf. The way I can explain this is that the net only has to learn a smooth curve from one eigenvalue to a better one, so there’s only one good answer to find, and any reasonable network finds it.

## 7. Takeaways (0:20)

In conclusion, a tiny net trained on what you actually care about beats the standard estimator. The learning rate is what matters for training, not the optimizer. And for a simple target like this, size and initialization don’t matter at all. The main limitations are no trading costs and only today’s surviving stocks. Thanks!
## If Reece or the professor would ask

- **Isn’t 2% tiny?** Ledoit–Wolf is already close to optimal in theory, so beating it at all is hard. It wins about 4 months out of 5.
- **Could it be overfitting?** I tuned on 2017 to 2019 and only touched the test years once at the end.
- **Why does SGD need such a big learning rate?** The loss is a small number, so the gradients are small. Scaling the loss moves SGD’s best rate and not Adam’s.
- **Why don’t size and init matter?** The net just learns one smooth curve, eigenvalue in, better eigenvalue out, so every network finds the same one.
- **How can you beat a theoretical baseline?** Ledoit–Wolf is optimal under its assumptions, like stocks behaving the same month to month. Real markets don’t, and my net learns from what actually happened, so it picks up some of what the theory misses. That’s also why the gain is only 2%.
