# Test Questions for LangGraph A2A Agent

These questions are designed to test the RAG (Retrieval-Augmented Generation) capabilities of the LangGraph agent using the PDF documents in the data folder.

## 📚 Document-Based Questions

### Federal Pell Grant Program
1. **"What is the maximum Pell Grant amount for the 2024-2025 academic year?"**
2. **"What are the eligibility requirements for receiving a Pell Grant?"**
3. **"How is the Expected Family Contribution (EFC) calculated for Pell Grants?"**
4. **"What happens to Pell Grant eligibility if a student drops out mid-semester?"**
5. **"Can graduate students receive Pell Grants?"**

### Direct Loan Program
6. **"What are the different types of Direct Loans available to students?"**
7. **"What is the difference between subsidized and unsubsidized Direct Loans?"**
8. **"What are the current interest rates for Direct Loans?"**
9. **"What is the maximum amount a student can borrow in Direct Loans?"**
10. **"What are the repayment options for Direct Loans?"**

### Academic Calendars and Cost of Attendance
11. **"How is the Cost of Attendance (COA) calculated for students?"**
12. **"What expenses are included in the Cost of Attendance calculation?"**
13. **"How do academic calendars affect financial aid disbursement?"**
14. **"What is the difference between direct and indirect costs in COA?"**
15. **"How does enrollment status affect Cost of Attendance?"**

### Applications and Verification
16. **"What documents are required for FAFSA verification?"**
17. **"What is the deadline for submitting the FAFSA application?"**
18. **"How does the verification process work for financial aid?"**
19. **"What happens if a student is selected for verification?"**
20. **"What are the consequences of providing false information on the FAFSA?"**

## 🔍 Cross-Document Questions

### Complex Scenarios
21. **"How does a student's Expected Family Contribution affect both Pell Grant eligibility and Direct Loan amounts?"**
22. **"What is the relationship between Cost of Attendance and the maximum amount a student can borrow in Direct Loans?"**
23. **"How do academic calendar changes impact both Pell Grant disbursement and loan repayment schedules?"**
24. **"What verification requirements apply to both Pell Grant and Direct Loan recipients?"**
25. **"How does enrollment status affect eligibility for both grants and loans?"**

### Policy and Process Questions
26. **"What are the key differences between need-based aid (Pell Grants) and available aid (Direct Loans)?"**
27. **"How do the application processes differ for grants versus loans?"**
28. **"What are the consequences of academic progress on both grant and loan eligibility?"**
29. **"How do institutional policies affect the packaging of different types of aid?"**
30. **"What are the appeal processes for denied financial aid applications?"**

## 🎯 Testing Categories

### **Basic Retrieval**
- Questions 1-20: Test basic document retrieval and information extraction

### **Complex Reasoning**
- Questions 21-25: Test ability to connect information across multiple documents

### **Policy Understanding**
- Questions 26-30: Test understanding of relationships between different aid programs

## 💡 Usage Instructions

1. **Start the A2A server** (if not already running):
   ```bash
   cd ..  # Go back to main project directory
   uv run python -m app
   ```

2. **Run the LangGraph agent**:
   ```bash
   cd langgraph_agent
   python test_agent.py
   ```

3. **Test with these questions**:
   - Start with simple questions (1-5) to verify basic RAG functionality
   - Progress to complex questions (21-30) to test advanced reasoning
   - Try follow-up questions to test multi-turn conversation

## 🔍 Expected Behaviors

- **RAG Tool Usage**: Questions should trigger the RAG tool to search PDF documents
- **Accurate Responses**: Answers should be based on the actual content of the PDFs
- **Source Attribution**: Responses should indicate they're based on the policy documents
- **Multi-turn Support**: Follow-up questions should maintain context

## 📊 Evaluation Criteria

- **Accuracy**: Does the agent provide correct information from the documents?
- **Completeness**: Does it cover all relevant aspects of the question?
- **Clarity**: Is the response well-structured and easy to understand?
- **Source Integration**: Does it properly use the RAG tool to find information?
