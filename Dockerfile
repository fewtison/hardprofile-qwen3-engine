ARG BASE_IMG
FROM ${BASE_IMG}
COPY handler.py /app/handler.py
CMD ["python", "-u", "/app/handler.py"]
