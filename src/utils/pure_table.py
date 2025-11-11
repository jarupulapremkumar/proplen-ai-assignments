import camelot
from datetime import datetime
import pandas as pd
from sqlalchemy import create_engine
import dlt
from src.utils.loguru_logging import logger



def parse_date(date_str: str):
    """
    Parses strings like 'Wed 1/11/06' or '1/11/06' → datetime.date.
    Returns None if parsing fails or if value is empty/invalid.
    """
    if not isinstance(date_str, str):
        return None

    date_str = date_str.strip()
    if not date_str:
        return None

    try:
        if " " in date_str:
            _, date_part = date_str.split(" ", 1)
        else:
            date_part = date_str
        return datetime.strptime(date_part.strip(), "%m/%d/%y").date()
    except Exception:
        return None


def parse_row(row):
    """
    Converts one row of extracted schedule text to structured fields.
    Drops invalid or empty-string values.
    """
    try:
        # Convert ID safely
        task_id_str = str(row.get("ID", "")).strip()
        if not task_id_str.isdigit():
            return None
        task_id = int(task_id_str)

        # Duration: extract numeric part safely
        duration_str = str(row.get("Duration", "")).strip()
        if not duration_str:
            return None
        duration_parts = duration_str.split()
        if not duration_parts or not duration_parts[0].isdigit():
            return None
        duration_days = int(duration_parts[0])

        # Parse dates
        start_date = parse_date(row.get("Start", ""))
        finish_date = parse_date(row.get("Finish", ""))

        # Task name
        task_name = str(row.get("Task Name", "")).strip()
        if not task_name:
            return None

        # Drop if any essential field is missing
        if None in [start_date, finish_date]:
            return None

        return {
            "task_id": task_id,
            "task_name": task_name,
            "duration_days": duration_days,
            "start_date": start_date,
            "finish_date": finish_date
        }

    except Exception:
        return None

def get_tables_from_pdf(pdf_path: str):
    """
    Extracts tables from the given PDF file using Camelot.

    Args:
        pdf_path: The path to the PDF file.

    Returns:
        A list of DataFrames extracted from the PDF.
    """
    tables = camelot.read_pdf(pdf_path, pages='all', flavor='hybrid', process_background=True, backend="ghostscript")
    return tables

def extract_schedule_data(tables):
    """
    Extracts and parses schedule data from a list of DataFrames.

    Args:
        tables: A list of DataFrames containing schedule data.

    Returns:
        A DataFrame with the extracted and parsed schedule data.
    """
    final_dfs = []
    for table in tables:
        df = table.df
        if df.empty:
            continue

        # Assume the row 1 (second row) contains column names
        new_columns = df.iloc[1].tolist()

        # Set new columns and drop the original row
        df.columns = new_columns
        df = df.drop(index=1).reset_index(drop=True)
        
        df = df[[col for col in df.columns if col in ('ID','Task Name', 'Duration', 'Start', 'Finish','ID\nTask Name')]][1:]
        if 'ID\nTask Name' in df.columns:
            df[['ID','Task Name']] = df['ID\nTask Name'].str.split('\n', expand=True)
            df = df.drop(columns=['ID\nTask Name'])

        
        
        final_dfs.append(df[1:])
        
        
    # Concatenate all cleaned DataFrames vertically
    f_df = pd.concat(final_dfs, ignore_index=True)
    f_df = f_df.apply(parse_row, axis=1).dropna()
    df_final = pd.DataFrame(list(f_df))

    logger.info("Extracted tables and converted to pdf")

    return df_final

# def save_to_sql(username: str, 
#                 password: str, 
#                 host: str, port: str, 
#                 database_name: str, 
#                 table_name: str, 
#                 df: pd.DataFrame):
    
#     # PostgreSQL connection string
#     engine = create_engine(f"postgresql+psycopg2://{username}:{password}@{host}:{port}/{database_name}")
    

#     # Create table automatically and insert data
#     df.to_sql(
#         name=table_name,
#         con=engine,
#         index=False,
#         if_exists="replace",   # options: 'replace', 'append', 'fail'
#     )
        
#     logger.info("Saved data to Postgres db")
def save_to_sql(table_name: str, df: pd.DataFrame):
    pipeline = dlt.pipeline(
    pipeline_name='postgres_insert_pipeline',
    destination='postgres',
    dataset_name='propens' #your destination schema name
    )

    load_info = pipeline.run(df, table_name= table_name)

def extract_tables_save_to_sql(pdf_path: str , table_name: str ,ENV):
    username = ENV["postgres"]["user"]
    password = ENV["postgres"]["password"]
    host = ENV["postgres"]["host"]
    port = ENV["postgres"]["port"]
    database_name = ENV["postgres"]["dbname"]

    tables = get_tables_from_pdf(pdf_path)
    df = extract_schedule_data(tables)
    # save_to_sql(username,password,host,port,database_name,table_name,df)
    save_to_sql(table_name,df)

    logger.info("processed the file")
    
    
