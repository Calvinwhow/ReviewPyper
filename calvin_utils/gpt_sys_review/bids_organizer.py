import pandas as pd
import json
import shutil
import os
from datetime import datetime
from pydantic.utils import deep_update

# JSON structure is:
# Subject (each sub has their own file)
#   -“Questions”
#       -short question name
    #       -exact question text
    #       -question answers
    #           -chunk 1,2,3… answers
    #       -question explanations
    #           -chunk 1,2,3… explanations
#   -“Chunks”
#       -Chunk number
#          -chunk date(s)
#          -chunk text
#   -Metadata 1,2,3...
#       -upload date, original filepath, etc. 
#       -Run parameters

class BIDSOrganizer():
    
    def __init__(self, bids_root, data_dir, 
                 master_list_path=None,
                 overwrite_questions=False,overwrite_preprocessed_files=True,
                 chunks_have_dates=True,
                 include_overall_answers=True):
        self.bids_root = bids_root
        self.data_dir = data_dir
        self.overwrite_questions = overwrite_questions
        self.overwrite_preprocessed_files = overwrite_preprocessed_files
        self.chunks_have_dates=chunks_have_dates
        self.include_overall_answers=include_overall_answers
        self.chunks_dir=os.path.join(self.data_dir, 'json_chunks')
        if not os.path.exists(self.chunks_dir):
            print(f"No 'json_chunks' folder found in {self.data_dir}. Not including chunks in BIDS database")
            self.chunks_dir=False

        self.env=self.load_env()
        self.master_list = self.load_master_list(master_list_path)
        self.new_metadata = self.build_metadata_entry()
        self.create_bids_structure()

    @staticmethod
    def find_latest_filename(filename_list, number_getter, initial_name=False):
        """
        Takes a list of names and finds the name with the highest-number suffix.
        
        Parameters:
        - filename_list (list): list of strings to choose from.
        - number_getter (function): function which extracts the relevant number string from the names. 
        - initial_name (str): if the default name does not include a number suffix, specify it here.

        Returns:
        - str: the string from filename_list with the highest-numbered suffix  
        """

        if len(filename_list) == 1:
            return filename_list[0]
        else:
            if initial_name and initial_name in filename_list:
                filename_list.remove(initial_name) # can't be the default if there are other lists, and lack of number screws up next step
            
            numbered={pd.to_numeric(number_getter(name), errors='coerce'): name for name in filename_list}

            return numbered[max(numbered.keys())]
           
    @staticmethod
    def read_json(json_file_path):
        """Reads JSON data from a file and returns it as a dictionary."""
        try:
            with open(json_file_path, 'r', encoding='UTF-8') as file:
                return json.load(file)
        except FileNotFoundError:
            print(f"Error: File {json_file_path} not found.")
            return {}
        # except json.JSONDecodeError:
        #     print("Error: Could not decode the JSON file.")
        #     return {}

    @staticmethod
    def save_to_json(output_path,dict):
        """
        Saves the DataFrame to a CSV file.

        Returns:
        - None
        """

        with open(output_path, 'w') as out_f:
            json.dump(dict, out_f, indent=4)

    @staticmethod
    def all_dates_to_isoformat(date_dict):
        for key, value in date_dict.items():
            if isinstance(value, dict):
                BIDSOrganizer.all_dates_to_isoformat(value)
            elif isinstance(value, str):
                date_dict[key] = pd.to_datetime(value).date().isoformat()
            elif isinstance(value, pd.Timestamp):
                date_dict[key] = value.isoformat()
        return date_dict


    def load_master_list(self, master_list_path=None):
        """
        Finds and loads the latest master list in the run directory
        
        Returns:
        - DataFrame: master list in Pandas DataFrame form.
        """
        if master_list_path is not None:
            self.master_list_name=os.path.basename(master_list_path)
            # return pd.read_csv(master_list_path, dtype={'MRN': str})
        else:
            lists = [file for file in os.listdir(self.data_dir) if ('master_list' in file and '.csv' in file) ]
            self.master_list_name=self.find_latest_filename(lists, lambda x:x.split('_')[-1].replace('.csv', ''), initial_name='master_list.csv')
            master_list_path=os.path.join(self.data_dir,self.master_list_name)

        return pd.read_csv(master_list_path, dtype={'MRN': str})

    def load_env(self):        
        """Finds and loads the latest env file, which contains all saved run parameters. 
        Removes the select_mrns entry, for PII reasons.

        Returns:
        - dict: environment dict with all run parameters except select_mrns
        """

        env_list=[name for name in os.listdir(self.data_dir) if 'env' in name]
        if env_list==[]:
            print(f'Could not find env in {self.data_dir}. Skipping')
            return None
    
        env_name=self.find_latest_filename(env_list, initial_name='env.json',
                                            number_getter=lambda name: name.split('_')[-1].replace('.json',''))
        env=self.read_json(os.path.join(self.data_dir, env_name))

        # selected_mrns needs to be removed for PII reasons. 
        # We don't actually use it here, but this step is still necessary
        selected_mrns=env.pop("select_mrns", None)

        return env

    
    def create_bids_structure(self):
        """
        Creates any BIDS folders that don't already exist

        Returns:
        - None
        """
        os.makedirs(self.bids_root, exist_ok=True)
        subject_dirs={}

        for subject in self.master_list['MRN'].unique():
            # Should probably edit this to take preexisting folder names and not just the MRNs used by reviewpyper
            subject_dir = os.path.join(self.bids_root, f'sub-{subject}')
            subject_dirs[subject] = subject_dir
            # os.makedirs(subject_dir, exist_ok=True)
            os.makedirs(os.path.join(subject_dir, 'ReviewPyper'), exist_ok=True)
        
        self.master_list['bids_directory'] = subject_dirs.values()
        self.bids_folders = {subject: os.path.join(dir, 'ReviewPyper') for subject, dir in subject_dirs.items()}


    def move_txt_files_to_bids(self):
        """Moves the raw and preprocessed note files into the BIDS directories"""

        for mrn in self.master_list['MRN'].unique():

            to_move ={'notes':os.path.join(self.data_dir, '_notes', f"{mrn}.txt"),
                      'preprocessed': os.path.join(self.data_dir, '_preprocessed', f"{mrn}_preprocessed.txt"),
                    #   'separated': os.path.join(self.data_dir, '_separated', f"{mrn}.txt"), # legacy naming, now called 'notes'
                    #   'preprocessed': os.path.join(self.data_dir, '_preprocessed', f"{mrn}.txt"), # legacy naming. now append '_preprocessed'
                    }
            
            for name, source_file in to_move.items():

                dest=os.path.join(self.bids_folders[mrn], f"{mrn}_{name}.txt")
             
                if not os.path.exists(source_file):
                    
                    orig_source_file=source_file
                    exists=False
                    
                    for i in range(3): # try adding up to 3 leading zeroes
                        basename=os.path.basename(source_file)
                        source_file=source_file.replace(basename,'0'+basename)
                        # print(f"File {orig_source_file} does not exist for subject {mrn}. Trying {source_file}")
                        if os.path.exists(source_file):
                            exists=True
                            break
                    
                    if exists:
                        shutil.copy(source_file, dest)
                    else:
                        print(f"File {orig_source_file} does not exist for subject {mrn}.")
                
                elif not self.overwrite_preprocessed_files and os.path.exists(dest):
                    continue
                else:
                    shutil.copy(source_file, dest)


    def build_question_entry(self, mrn, subject_dict, question_dict, run_suffix=''):
        """
        Retrieves the question and answer data and reformats to fit our json structure.
        
        Parameters:
        -subject_dict (dict): Subject's entry in the extraction json, with all their question answers
        -question_dict (dict): dictionary of question names and question text

        Returns:
        - dict: dict containing the subject's question and answer information, formatted to be the "question" entry in the final json
        """

        q_entry={q_name:{'question_text'+run_suffix:q_text} for q_name, q_text in question_dict.items()}

        for q_name, q_data in q_entry.items():

            full_q_text=q_data['question_text'+run_suffix]
            q_entry[q_name]['answers'+run_suffix]=subject_dict[full_q_text]
            
            if self.include_overall_answers and q_name in self.master_list.columns:
                overall_value=self.master_list[self.master_list['MRN']==mrn][q_name].values[0]
                q_entry[q_name]['answers'+run_suffix]['overall']=int(overall_value) if pd.notnull(overall_value) else ""

            elif self.include_overall_answers and q_name not in self.master_list.columns: 
                # The user is warned about this in update_all_bids_jsons, so no need to warn them here. Just set the overall answer to blank.
                q_entry[q_name]['answers'+run_suffix]['overall']=""
                
            q_entry[q_name]['explanations'+run_suffix]=subject_dict.get(f"EXPLANATION: {full_q_text}", '')

        return q_entry

    def build_chunks_entry(self, mrn, run_suffix=''):
        """
        Retrieves the chunks for a subject from chunks_dir and reformats them to fit our json structure.
        
        Returns:
        - dict: dict containing the subject's chunks and their metadata, formatted to be the "chunks" entry in the final json
        """

        if self.chunks_dir is False:
            return {}
        
        chunk_files = [file for file in os.listdir(self.chunks_dir) if mrn in file]
        chunk_json = self.find_latest_filename(chunk_files, 
                                               lambda x:x.split('_')[-1].replace('.json',''), 
                                               f"{mrn}_chunks.json")
        chunks_dict=self.read_json(os.path.join(self.chunks_dir,chunk_json))
        if run_suffix=='':
            return chunks_dict
        
        renamed_dict={chunk_name:{} for chunk_name in chunks_dict.keys()}

        for chunk_name, chunk_data in chunks_dict.items():
            if self.chunks_have_dates:
                renamed_dict[chunk_name]['text'+run_suffix]=chunk_data['text']
                renamed_dict[chunk_name]['metadata'+run_suffix]=self.all_dates_to_isoformat(chunk_data['metadata'])
            else:
                renamed_dict[chunk_name]['text'+run_suffix]=chunk_data

        return renamed_dict 

    def build_metadata_entry(self,):
        """
        Retrieves run metadata and formats it.
        
        Returns:
        - dict: dict containing the run metadata, which is the same for every subject, formatted to be the "chunks" entry in the final jsons
        """
        new_metadata={}
        new_metadata['date_uploaded']=datetime.now().isoformat()
        new_metadata['original_directory']=self.data_dir
        new_metadata['run_env'] = self.env

        return new_metadata


    def build_subject_json(self, mrn, subject_dict, question_dict, run_suffix=''):
        """
        Combines all of a subject's data from a single run and puts it in the desired output format.

        Parameters:
        -subject_dict (dict): Subject's entry in the extraction json, with all their question answers
        -question_dict (dict): dictionary of question names and question text

        Returns:
        - dict: dict containing the all subject's formatted data for this run.
        """
        
        new_dict={'questions' : self.build_question_entry(mrn, subject_dict, question_dict, run_suffix=run_suffix),
                  'chunks' : self.build_chunks_entry(mrn, run_suffix),
                  'metadata'+run_suffix : self.new_metadata # original metadata is just chunk dates, which have been moved to the 'chunks' header, so not needed. Overwrite.
                  }
        
        return new_dict


    def update_subject_json_in_bids(self, old_json_path, new_data,):
        """Either saves the subject's json to their BIDS directory, or updates the json with data from this run if the json already exists."""

        if os.path.isfile(old_json_path):
            
            old_data=self.read_json(old_json_path)
            # old_data.update(new_data)
            merged=deep_update(old_data, new_data)
            self.save_to_json(old_json_path, merged)

        else:
            self.save_to_json(old_json_path,new_data)


    def update_all_bids_jsons(self, json_file_path,question_dict=None):
        """
        Adds all json data from a single ReviewPyper run to subject's json files in BIDS folders
        
        Parameters:
        - json_file_path (str): path to the reviewpyper extraction output json for this run.

        Returns:
        - None
        """

        extraction_json = self.read_json(json_file_path)
        # json_name = os.path.basename(json_file_path)

        for mrn, data in extraction_json.items():

            if mrn not in self.master_list['MRN'].values:
                print(f"MRN {mrn} from the JSON does not correspond to any MRN in the master list.")
                continue

            output_file_path = os.path.join(self.bids_folders[mrn], f"{mrn}_reviewpyper_results.json")

            if os.path.isfile(output_file_path):

                old_data=self.read_json(output_file_path)
                metadata_keys = [key for key in old_data.keys()  if 'metadata' in key]
                latest_key=self.find_latest_filename(metadata_keys,
                                                     lambda x: x.split('_')[-1])
                run_number=int(latest_key.split('_')[-1])+1
                
            else: 
                run_number=1

            if question_dict is None:
                question_dict={q_name:q_text for q_text, q_name in self.env["extraction_questions"].items()}


            rebuilt_data=self.build_subject_json(mrn, data, question_dict, run_suffix=f'_{run_number:03}')

            self.update_subject_json_in_bids(output_file_path,rebuilt_data)


    def organize(self, json_file_path=None,question_dict=None,):
        """
        Adds all data from a single ReviewPyper run to BIDS folders
        
        Parameters:
        - json_file_path (str): path to the reviewpyper extraction output json for this run.
        If not specified, this method assumes it is in the default location: {self.data_dir}/json_evaluated/'emr_strict_extraction_evaluations_mapped_{some_number}.json'

        Returns:
        - None
        """
        if question_dict is None and self.env is None:
            raise FileNotFoundError('No env found. Please provide a question dictionary.')
        elif question_dict is None:
            question_dict={q_name:q_text for q_text, q_name in self.env["extraction_questions"].items()}

        if self.include_overall_answers:
            for q_name, _ in question_dict.items():
                if q_name not in self.master_list.columns:
                    print(f"""Warning: "{q_name}" not found in master list columns. Overall answers for this question will not be included.""")
                    continue

        if json_file_path is None:
            json_names=[name for name in os.listdir(os.path.join(self.data_dir, 'json_evaluated')) if 'mapped.json' in name]
            json_file_path=os.path.join(self.data_dir,
                                        'json_evaluated',
                                        self.find_latest_filename(json_names,
                                                                  lambda x: x.replace('.json','').split('_')[-2],
                                                                  initial_name='emr_strict_extraction_evaluations_mapped.json'
                                                                  )
                                        )
            # json_file_path=os.path.join(self.data_dir, 'json_evaluated/emr_strict_extraction_evaluations_mapped.json')
            # json_file_path=os.path.join(self.data_dir, 'json_evaluated/emr_strict_extraction_evaluations_mapped.json')
                        
        self.move_txt_files_to_bids()

        self.update_all_bids_jsons(json_file_path,question_dict=question_dict)
        self.master_list.to_csv(os.path.join(self.bids_root, self.master_list_name), index=False)

        print('Moved all files to BIDS directories at '+self.bids_root)

