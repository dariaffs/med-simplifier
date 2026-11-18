# Based on EhimeNLP/MultiMSDcorpus
# Modified: absolute paths to fit project structure

# Original: https://github.com/EhimeNLP/MultiMSDcorpus
# Paper: Horiguchi et al., ACL 2025 Findings

import os
import re
import stanza

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "scraping", "raw_data", "ru")  # modified: absolute path
CLEANED_DIR = os.path.join(os.path.dirname(__file__), "cleaned_data", "ru")  # modified: absolute path

stanza.download('ru')
segmenter = stanza.Pipeline('ru', processors='tokenize')

def _process_and_write(input_file, output_file):
    text = ""
    for line in input_file:
        text += line.replace("\n", " ")
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'\s([?.!,:;])', r'\1', text)
    text = re.sub(r'(\() ', r'\1', text)
    text = re.sub(r' (\))', r'\1', text)
    doc = segmenter(text)
    for i in doc.sentences:
        i = i.text
        i = re.sub(r': [A-Z]', lambda m: m.group(0).replace(' ', '\n'), i)
        output_file.write(i+"\n")

def sentence_split(section, pro_files, ama_files):
   for pro_file, ama_file in zip(pro_files, ama_files):
        pro_input_path = os.path.join(DATA_DIR, "professional", f"section{section}", pro_file)  # modified: absolute path
        ama_input_path = os.path.join(DATA_DIR, "amateur", f"section{section}", ama_file)  # modified: absolute path
        pro_output_path = os.path.join(CLEANED_DIR, "professional", f"section{section}", pro_file)  # modified: absolute path
        ama_output_path = os.path.join(CLEANED_DIR, "amateur", f"section{section}", ama_file)  # modified: absolute path

        with open(pro_input_path, "r") as pro_in, \
             open(ama_input_path, "r") as ama_in, \
             open(pro_output_path, "w") as pro_out, \
             open(ama_output_path, "w") as ama_out:

            _process_and_write(pro_in, pro_out)
            _process_and_write(ama_in, ama_out)

def main():
   pro_base_dir = os.path.join(DATA_DIR, "professional", "section")  # modified: absolute path
   ama_base_dir = os.path.join(DATA_DIR, "amateur", "section")  # modified: absolute path
   max_section = max(int(d[len("section"):]) for d in os.listdir(os.path.join(DATA_DIR, "professional")) if d.startswith("section"))
   for section in range(1, max_section + 1):
        if not os.path.isdir(pro_base_dir + str(section)):  # modified: skip missing sections
            continue
        os.makedirs(os.path.join(CLEANED_DIR, "professional", f"section{section}"), exist_ok=True)  # modified: absolute path
        os.makedirs(os.path.join(CLEANED_DIR, "amateur", f"section{section}"), exist_ok=True)  # modified: absolute path
        pro_files = sorted([f for f in os.listdir(pro_base_dir + str(section)) if os.path.isfile(os.path.join(pro_base_dir + str(section), f))])
        ama_files = sorted([f for f in os.listdir(ama_base_dir + str(section)) if os.path.isfile(os.path.join(ama_base_dir + str(section), f))])
        print("section"+ str(section) + "：" + str(len(pro_files)))  # logging
        sentence_split(section, pro_files, ama_files)

if __name__ == '__main__':
    main()
