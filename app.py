import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

st.set_page_config(page_title="Market Basket Analysis", layout="wide")



st.title("Market Basket Analysis using Apriori Algorithm")
st.markdown("This dashboard analyzes transactions to discover frequent itemsets and association rules.")

st.divider()




sample_transactions = [
    ["milk", "bread", "eggs"],
    ["milk", "butter"],
    ["bread", "eggs"],
    ["milk", "bread"],
    ["butter", "eggs"],
    ["milk", "bread", "butter"]
]

col1, col2 = st.columns(2)

with col1:
    data_option = st.selectbox("Data Source", ["Sample Dataset", "User Input"])

with col2:
    st.write("")

transactions = []

if data_option == "Sample Dataset":
    transactions = sample_transactions
    st.subheader("Dataset Preview")
    st.write(transactions)

else:
    user_input = st.text_area("Enter Transactions (comma separated per line)")

    for line in user_input.split("\n"):
        items = [x.strip() for x in line.split(",") if x.strip()]
        if items:
            transactions.append(items)

    st.subheader("Input Preview")
    st.write(transactions)

st.divider()



col3, col4 = st.columns(2)

with col3:
    min_support = st.slider("Minimum Support", 0.1, 0.8, 0.3)

with col4:
    min_confidence = st.slider("Minimum Confidence", 0.1, 0.9, 0.5)

st.divider()



if st.button("Run Analysis"):

    te = TransactionEncoder()
    te_array = te.fit(transactions).transform(transactions)
    df = pd.DataFrame(te_array, columns=te.columns_)

    frequent_itemsets = apriori(df, min_support=min_support, use_colnames=True)

    
    frequent_itemsets['length'] = frequent_itemsets['itemsets'].apply(lambda x: len(x))

    rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence)

    col5, col6, col7 = st.columns(3)

    col5.metric("Transactions", len(transactions))
    col6.metric("Frequent Itemsets", len(frequent_itemsets))
    col7.metric("Rules", len(rules))

    st.divider()

    

    st.subheader("Itemsets by Size")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("**1-Itemsets**")
        st.dataframe(frequent_itemsets[frequent_itemsets['length'] == 1])

    with c2:
        st.markdown("**2-Itemsets**")
        st.dataframe(frequent_itemsets[frequent_itemsets['length'] == 2])

    with c3:
        st.markdown("**3-Itemsets**")
        st.dataframe(frequent_itemsets[frequent_itemsets['length'] == 3])

    st.divider()

    
    col8, col9 = st.columns(2)

    with col8:
        st.subheader("All Frequent Itemsets")
        st.dataframe(frequent_itemsets)

    with col9:
        st.subheader("Association Rules")

        if not rules.empty:
            st.dataframe(rules[["antecedents", "consequents", "support", "confidence", "lift"]])
        else:
            st.write("No rules generated for these parameters.")

    st.divider()

   
    st.subheader("Item Frequency Analysis")

    item_counts = df.sum().sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(10, 4))
    item_counts.plot(kind="bar", ax=ax)
    ax.set_xlabel("Items")
    ax.set_ylabel("Frequency")

    st.pyplot(fig)