import pandas as pd
import json

class DateMatcher():
    """ 
    Takes a dataframe to_assign and finds the closest corresponding dates in target_dates, 
    then adds the data from target_dates to to_assign. All rows from to_assign are kept, 
    but only the matching rows from target_dates are.
    
    Matching process:
    - If exact match is present, use that
    - If not present, use closest date. Doesn't matter if it's before or after.
    - One date in target_dates may be assigned to multiple rows in to_assign,
        if it is the closest date for more than 1 row.  
    """
    def __init__(self, date_col,to_assign, target_dates=None, extraction_json_path=None,):

        if target_dates is None and extraction_json_path is not None:
            print(f"Getting target dates from extraction json at {extraction_json_path}")
            self.target_dates=self.get_chunks_from_extraction_json(extraction_json_path)
        elif target_dates is not None and extraction_json_path is None:
            self.target_dates=target_dates
        elif target_dates is not None and extraction_json_path is not None:
            raise ValueError("Please provide either target_dates or extraction_json_path, not both.")
        else:
            raise ValueError("Please provide either target_dates or extraction_json_path.")

        self.to_assign=to_assign
        self.date_col=date_col

    @staticmethod
    def get_chunks_from_extraction_json(json_file_path):
        """Takes an extraction json from a given run and gets all chunk dates for each subject"""
        with open(json_file_path, 'r', encoding='UTF-8') as file:
            myjson=json.load(file)

        chunk_info={mrn:data['metadata'] for mrn, data in myjson.items()}

        chunklist=[]
        for mrn,sub_chunks in chunk_info.items():
            for chunk_name, metadata in sub_chunks.items():
                chunklist.append([mrn,chunk_name,metadata['date']])
        
        chunkdf=pd.DataFrame(chunklist, columns=["MRN",'chunk','date'])
        chunkdf['date']=pd.to_datetime(chunkdf['date']).dt.date
        chunkdf['MRN']=chunkdf['MRN'].astype(int)

        return chunkdf
        
    @staticmethod
    def nearest_with_difference( date_to_assign, date_list,):
        """Given a date date_to_assign, finds the closest date form those given in date_list.
        
        Returns:
         - tuple: the closest date from date_list and the difference between it and date_to_assign
         """

        # date=min(date_list, key=lambda x: abs(x - date_to_assign))
        diffs=[[date, date-date_to_assign] for date in date_list]
        
        return min(diffs, key=lambda x: abs(x[1]))

    def add_matched_dates_to_subject(self, subject_target_dates, subject_to_assign):
        """Takes all the rows from a given subject and assigns dates to them
        
        Returns:
        - df: subject_to_assign, with 'matched_date' and 'matched_date_difference' columns added 
        """

        self.diffs=[self.nearest_with_difference(date,subject_target_dates[self.date_col]) for date in subject_to_assign[self.date_col]]
        subject_to_assign['matched_date'],subject_to_assign['matched_date_difference']=list(map(list, zip(*self.diffs)))

        return subject_to_assign

    def match_all(self):
        """Matches all rows in to_assign to a row from target_dates.
        Returns:
        - df: to_assign, with data from target_dates added by matching dates. 
            May contain duplicate rows from to_assign, if more than one row in target_dates was a match. 
            These will be marked in the 'multiple_matching_targets' column if present.
        """
        all=[]
        for mrn, subassign in self.to_assign.groupby('MRN'):
            # print(mrn)
            sub_targets=self.target_dates[self.target_dates['MRN']==mrn]

            if len(sub_targets)==0:
                print(f"{mrn} not found in target dataframe")
                all.append(subassign)
                continue

            assigned=self.add_matched_dates_to_subject(sub_targets, subassign)
            all.append(assigned)
        
        assigned_df=pd.concat(all)
        self.output=pd.merge(assigned_df, self.target_dates, how='left', 
                     left_on=['MRN','matched_date'], 
                     right_on=['MRN',self.date_col])

        dupes=self.output.duplicated(['MRN','date_x'],keep=False)
        if any(dupes):
            self.output['multiple_matching_targets']=1*dupes
        # print(len(self.target_dates),len(self.to_assign),len(assigned_df),len(out),len(all))
        
        return self.output

    
