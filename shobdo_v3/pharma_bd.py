"""Bangladesh DGDA/MedEx pharmaceutical grounding and prescription-to-Bangla speech helpers."""

from __future__ import annotations

from difflib import SequenceMatcher
import json
import re
from typing import Any
import unicodedata

BD_MEDICINES: tuple[dict[str, str], ...] = (
    {"brand": "Napa", "generic": "Paracetamol", "strength": "500mg", "form": "Tab"},
    {"brand": "Napa Extra", "generic": "Paracetamol + Caffeine", "strength": "500mg+65mg", "form": "Tab"},
    {"brand": "Napa Extend", "generic": "Paracetamol SR", "strength": "665mg", "form": "Tab"},
    {"brand": "Napa Syrup", "generic": "Paracetamol", "strength": "120mg/5ml", "form": "Syrup"},
    {"brand": "Ace", "generic": "Paracetamol", "strength": "500mg", "form": "Tab"},
    {"brand": "Ace Plus", "generic": "Paracetamol + Caffeine", "strength": "500mg+65mg", "form": "Tab"},
    {"brand": "Renova", "generic": "Paracetamol", "strength": "500mg", "form": "Tab"},
    {"brand": "Tamen", "generic": "Paracetamol", "strength": "500mg", "form": "Tab"},
    {"brand": "Sergel", "generic": "Esomeprazole", "strength": "20mg", "form": "Cap"},
    {"brand": "Sergel", "generic": "Esomeprazole", "strength": "40mg", "form": "Cap"},
    {"brand": "Maxpro", "generic": "Esomeprazole", "strength": "20mg", "form": "Tab"},
    {"brand": "Maxpro", "generic": "Esomeprazole", "strength": "40mg", "form": "Tab"},
    {"brand": "Nexum", "generic": "Esomeprazole", "strength": "20mg", "form": "Cap"},
    {"brand": "Esoral", "generic": "Esomeprazole", "strength": "20mg", "form": "Cap"},
    {"brand": "Seclo", "generic": "Omeprazole", "strength": "20mg", "form": "Cap"},
    {"brand": "Losectil", "generic": "Omeprazole", "strength": "20mg", "form": "Cap"},
    {"brand": "Pantonix", "generic": "Pantoprazole", "strength": "20mg", "form": "Tab"},
    {"brand": "Pantonix", "generic": "Pantoprazole", "strength": "40mg", "form": "Tab"},
    {"brand": "Finix", "generic": "Rabeprazole", "strength": "20mg", "form": "Tab"},
    {"brand": "Xeldrin", "generic": "Dexlansoprazole", "strength": "30mg", "form": "Cap"},
    {"brand": "Entacyd Plus", "generic": "Al-OH + Mg-OH + Simethicone", "strength": "200ml", "form": "Susp"},
    {"brand": "Gavisol", "generic": "Sodium Alginate + Bicarbonate", "strength": "200ml", "form": "Susp"},
    {"brand": "Monas", "generic": "Montelukast", "strength": "10mg", "form": "Tab"},
    {"brand": "Montair", "generic": "Montelukast", "strength": "10mg", "form": "Tab"},
    {"brand": "M-Kast", "generic": "Montelukast", "strength": "10mg", "form": "Tab"},
    {"brand": "Fexo", "generic": "Fexofenadine", "strength": "120mg", "form": "Tab"},
    {"brand": "Fexo", "generic": "Fexofenadine", "strength": "180mg", "form": "Tab"},
    {"brand": "Alatrol", "generic": "Cetirizine", "strength": "10mg", "form": "Tab"},
    {"brand": "Histacin", "generic": "Chlorpheniramine", "strength": "4mg", "form": "Tab"},
    {"brand": "Deslor", "generic": "Desloratadine", "strength": "5mg", "form": "Tab"},
    {"brand": "Rupada", "generic": "Rupatadine", "strength": "10mg", "form": "Tab"},
    {"brand": "Deflux", "generic": "Domperidone", "strength": "10mg", "form": "Tab"},
    {"brand": "Omidon", "generic": "Domperidone", "strength": "10mg", "form": "Tab"},
    {"brand": "Motigut", "generic": "Domperidone", "strength": "10mg", "form": "Tab"},
    {"brand": "Azith", "generic": "Azithromycin", "strength": "500mg", "form": "Tab"},
    {"brand": "Zimax", "generic": "Azithromycin", "strength": "500mg", "form": "Tab"},
    {"brand": "Azithromycin", "generic": "Azithromycin", "strength": "500mg", "form": "Tab"},
    {"brand": "Fimoxyl", "generic": "Amoxicillin", "strength": "500mg", "form": "Cap"},
    {"brand": "Moxaclav", "generic": "Amoxicillin + Clavulanic Acid", "strength": "625mg", "form": "Tab"},
    {"brand": "Ciprocin", "generic": "Ciprofloxacin", "strength": "500mg", "form": "Tab"},
    {"brand": "Cef-3", "generic": "Cefixime", "strength": "200mg", "form": "Cap"},
    {"brand": "Zinnat", "generic": "Cefuroxime", "strength": "500mg", "form": "Tab"},
    {"brand": "Flagyl", "generic": "Metronidazole", "strength": "400mg", "form": "Tab"},
    {"brand": "Amodis", "generic": "Metronidazole", "strength": "400mg", "form": "Tab"},
    {"brand": "Bactrim DS", "generic": "Sulfamethoxazole + Trimethoprim", "strength": "800/160mg", "form": "Tab"},
    {"brand": "Amdocal", "generic": "Amlodipine", "strength": "5mg", "form": "Tab"},
    {"brand": "Bizoran", "generic": "Amlodipine + Olmesartan", "strength": "5/20mg", "form": "Tab"},
    {"brand": "Osartil", "generic": "Losartan Potassium", "strength": "50mg", "form": "Tab"},
    {"brand": "Losardil", "generic": "Losartan Potassium", "strength": "50mg", "form": "Tab"},
    {"brand": "Concor", "generic": "Bisoprolol", "strength": "2.5mg", "form": "Tab"},
    {"brand": "Comet", "generic": "Metformin", "strength": "500mg", "form": "Tab"},
    {"brand": "Comet XR", "generic": "Metformin XR", "strength": "500mg", "form": "Tab"},
    {"brand": "Linatab", "generic": "Linagliptin", "strength": "5mg", "form": "Tab"},
    {"brand": "Empa", "generic": "Empagliflozin", "strength": "10mg", "form": "Tab"},
    {"brand": "Atorva", "generic": "Atorvastatin", "strength": "10mg", "form": "Tab"},
    {"brand": "Ecosprin", "generic": "Aspirin", "strength": "75mg", "form": "Tab"},
    {"brand": "Clopid", "generic": "Clopidogrel", "strength": "75mg", "form": "Tab"},
    {"brand": "Tufnil", "generic": "Tolfenamic Acid", "strength": "200mg", "form": "Tab"},
    {"brand": "Tofen", "generic": "Ketotifen", "strength": "1mg", "form": "Tab"},
    {"brand": "Brodil", "generic": "Salbutamol", "strength": "4mg", "form": "Tab"},
    {"brand": "Doxiva", "generic": "Doxofylline", "strength": "200mg", "form": "Tab"},
    {"brand": "Adryl", "generic": "Diphenhydramine", "strength": "100ml", "form": "Syrup"},
    {"brand": "Tuska", "generic": "Guaifenesin + Dextromethorphan", "strength": "100ml", "form": "Syrup"},
    {"brand": "Orsaline-N", "generic": "ORS", "strength": "Sachet", "form": "Powder"},
    {"brand": "Ceevit", "generic": "Ascorbic Acid", "strength": "250mg", "form": "Tab"},
    {"brand": "Neuro-B", "generic": "Vitamin B1+B6+B12", "strength": "100+200+200", "form": "Tab"},
    {"brand": "Neobion", "generic": "Vitamin B1+B6+B12", "strength": "100+200+200", "form": "Tab"},
    {"brand": "Coralcal-D", "generic": "Calcium + Vitamin D3", "strength": "500mg+200IU", "form": "Tab"},
    {"brand": "Calbo-D", "generic": "Calcium + Vitamin D3", "strength": "500mg+200IU", "form": "Tab"},
    {"brand": "D-Rise", "generic": "Cholecalciferol", "strength": "20000IU", "form": "Cap"},
    {"brand": "Filwel Gold", "generic": "Multivitamin + Minerals", "strength": "Standard", "form": "Tab"},
    {"brand": "Bextram Gold", "generic": "Multivitamin + Minerals", "strength": "Standard", "form": "Tab"},
    {"brand": "Xinc", "generic": "Zinc Sulfate", "strength": "20mg", "form": "Tab"},
    {"brand": "Folic Acid", "generic": "Folic Acid", "strength": "5mg", "form": "Tab"},
    {"brand": "Rivotril", "generic": "Clonazepam", "strength": "0.5mg", "form": "Tab"},
    {"brand": "Bactrocin", "generic": "Mupirocin", "strength": "2%", "form": "Ointment"},
    {"brand": "Sermion", "generic": "Nicergoline", "strength": "10mg", "form": "Tab"},
    {"brand": "Uromax", "generic": "Tamsulosin", "strength": "0.4mg", "form": "Cap"},
    {"brand": "Algin", "generic": "Tiemonium Methylsulfate", "strength": "50mg", "form": "Tab"},
    {"brand": "Visceralgin", "generic": "Tiemonium Methylsulfate", "strength": "50mg", "form": "Tab"},
    {"brand": "Hysomide", "generic": "Hyoscine Butylbromide", "strength": "10mg", "form": "Tab"},
    {"brand": "Rolac", "generic": "Ketorolac", "strength": "10mg", "form": "Tab"},
    {"brand": "Naprosyn", "generic": "Naproxen", "strength": "500mg", "form": "Tab"},
    {"brand": "Acelon", "generic": "Aceclofenac", "strength": "100mg", "form": "Tab"},
    {"brand": "Flexi", "generic": "Aceclofenac", "strength": "100mg", "form": "Tab"},
    {"brand": "Clofenac", "generic": "Diclofenac Sodium", "strength": "50mg", "form": "Tab"},
    {"brand": "Maxbon", "generic": "Calcium + Vitamin D3", "strength": "500mg", "form": "Tab"},
    # Cardiology / Hypertension
    {"brand": "Camlodin", "generic": "Amlodipine", "strength": "5mg", "form": "Tab"},
    {"brand": "Amlopin", "generic": "Amlodipine", "strength": "5mg", "form": "Tab"},
    {"brand": "Amdocal Plus", "generic": "Amlodipine + Atenolol", "strength": "5mg+50mg", "form": "Tab"},
    {"brand": "Bizoran", "generic": "Amlodipine + Olmesartan", "strength": "5/40mg", "form": "Tab"},
    {"brand": "Osartil", "generic": "Losartan Potassium", "strength": "25mg", "form": "Tab"},
    {"brand": "Osartil", "generic": "Losartan Potassium", "strength": "100mg", "form": "Tab"},
    {"brand": "Osartil Plus", "generic": "Losartan + Hydrochlorothiazide", "strength": "50/12.5mg", "form": "Tab"},
    {"brand": "Olmesan", "generic": "Olmesartan", "strength": "20mg", "form": "Tab"},
    {"brand": "Olmesan Plus", "generic": "Olmesartan + Hydrochlorothiazide", "strength": "20/12.5mg", "form": "Tab"},
    {"brand": "Telma", "generic": "Telmisartan", "strength": "40mg", "form": "Tab"},
    {"brand": "Telma", "generic": "Telmisartan", "strength": "80mg", "form": "Tab"},
    {"brand": "Telsartan", "generic": "Telmisartan", "strength": "40mg", "form": "Tab"},
    {"brand": "Camlosart", "generic": "Amlodipine + Valsartan", "strength": "5/80mg", "form": "Tab"},
    {"brand": "Diovan", "generic": "Valsartan", "strength": "80mg", "form": "Tab"},
    {"brand": "Concor", "generic": "Bisoprolol", "strength": "5mg", "form": "Tab"},
    {"brand": "Bislol", "generic": "Bisoprolol", "strength": "2.5mg", "form": "Tab"},
    {"brand": "Bislol", "generic": "Bisoprolol", "strength": "5mg", "form": "Tab"},
    {"brand": "Tenormin", "generic": "Atenolol", "strength": "50mg", "form": "Tab"},
    {"brand": "Indever", "generic": "Propranolol", "strength": "10mg", "form": "Tab"},
    {"brand": "Indever", "generic": "Propranolol", "strength": "40mg", "form": "Tab"},
    {"brand": "Carvista", "generic": "Carvedilol", "strength": "6.25mg", "form": "Tab"},
    {"brand": "Nebita", "generic": "Nebivolol", "strength": "5mg", "form": "Tab"},
    {"brand": "Ramoril", "generic": "Ramipril", "strength": "2.5mg", "form": "Tab"},
    {"brand": "Ramoril", "generic": "Ramipril", "strength": "5mg", "form": "Tab"},
    {"brand": "Rosuva", "generic": "Rosuvastatin", "strength": "10mg", "form": "Tab"},
    {"brand": "Rovast", "generic": "Rosuvastatin", "strength": "10mg", "form": "Tab"},
    {"brand": "Atorva", "generic": "Atorvastatin", "strength": "20mg", "form": "Tab"},
    {"brand": "Tiginor", "generic": "Atorvastatin", "strength": "10mg", "form": "Tab"},
    {"brand": "Anclog", "generic": "Clopidogrel", "strength": "75mg", "form": "Tab"},
    {"brand": "Ecosprin", "generic": "Aspirin", "strength": "150mg", "form": "Tab"},
    {"brand": "Carva", "generic": "Aspirin", "strength": "75mg", "form": "Tab"},
    {"brand": "Lasix", "generic": "Furosemide", "strength": "40mg", "form": "Tab"},
    {"brand": "Fusid", "generic": "Furosemide", "strength": "40mg", "form": "Tab"},
    {"brand": "Frulac", "generic": "Furosemide + Spironolactone", "strength": "20/50mg", "form": "Tab"},
    {"brand": "Edemid", "generic": "Spironolactone", "strength": "25mg", "form": "Tab"},
    {"brand": "Nitrocard SR", "generic": "Nitroglycerin", "strength": "2.6mg", "form": "Tab"},
    {"brand": "Nitromint", "generic": "Nitroglycerin", "strength": "0.4mg/spray", "form": "Spray"},
    {"brand": "Vastarel MR", "generic": "Trimetazidine", "strength": "35mg", "form": "Tab"},
    {"brand": "Metacard MR", "generic": "Trimetazidine", "strength": "35mg", "form": "Tab"},
    {"brand": "Centoxin", "generic": "Digoxin", "strength": "0.25mg", "form": "Tab"},
    # Diabetes / Endocrinology
    {"brand": "Comet", "generic": "Metformin", "strength": "850mg", "form": "Tab"},
    {"brand": "Glucophage", "generic": "Metformin", "strength": "500mg", "form": "Tab"},
    {"brand": "Diamicron MR", "generic": "Gliclazide", "strength": "30mg", "form": "Tab"},
    {"brand": "Diamicron MR", "generic": "Gliclazide", "strength": "60mg", "form": "Tab"},
    {"brand": "Consucon", "generic": "Gliclazide", "strength": "80mg", "form": "Tab"},
    {"brand": "Amaryl", "generic": "Glimepiride", "strength": "1mg", "form": "Tab"},
    {"brand": "Amaryl", "generic": "Glimepiride", "strength": "2mg", "form": "Tab"},
    {"brand": "Secrin", "generic": "Glimepiride", "strength": "2mg", "form": "Tab"},
    {"brand": "Januvia", "generic": "Sitagliptin", "strength": "100mg", "form": "Tab"},
    {"brand": "Janumet", "generic": "Sitagliptin + Metformin", "strength": "50/500mg", "form": "Tab"},
    {"brand": "Silinor", "generic": "Sitagliptin", "strength": "100mg", "form": "Tab"},
    {"brand": "Silinor M", "generic": "Sitagliptin + Metformin", "strength": "50/500mg", "form": "Tab"},
    {"brand": "Linatab M", "generic": "Linagliptin + Metformin", "strength": "2.5/500mg", "form": "Tab"},
    {"brand": "Lino", "generic": "Linagliptin", "strength": "5mg", "form": "Tab"},
    {"brand": "Galvus", "generic": "Vildagliptin", "strength": "50mg", "form": "Tab"},
    {"brand": "Galvus Met", "generic": "Vildagliptin + Metformin", "strength": "50/500mg", "form": "Tab"},
    {"brand": "Viglip", "generic": "Vildagliptin", "strength": "50mg", "form": "Tab"},
    {"brand": "Jardiance", "generic": "Empagliflozin", "strength": "10mg", "form": "Tab"},
    {"brand": "Empa", "generic": "Empagliflozin", "strength": "25mg", "form": "Tab"},
    {"brand": "Empa M", "generic": "Empagliflozin + Metformin", "strength": "5/500mg", "form": "Tab"},
    {"brand": "Forxiga", "generic": "Dapagliflozin", "strength": "10mg", "form": "Tab"},
    {"brand": "Dapazin", "generic": "Dapagliflozin", "strength": "10mg", "form": "Tab"},
    {"brand": "Mixtard 30", "generic": "Human Insulin 30/70", "strength": "100IU/ml", "form": "Inj"},
    {"brand": "Lantus", "generic": "Insulin Glargine", "strength": "100IU/ml", "form": "Inj"},
    {"brand": "NovoRapid", "generic": "Insulin Aspart", "strength": "100IU/ml", "form": "Inj"},
    {"brand": "Pioglit", "generic": "Pioglitazone", "strength": "15mg", "form": "Tab"},
    {"brand": "Thyrox", "generic": "Levothyroxine", "strength": "25mcg", "form": "Tab"},
    {"brand": "Thyrox", "generic": "Levothyroxine", "strength": "50mcg", "form": "Tab"},
    {"brand": "Thyrox", "generic": "Levothyroxine", "strength": "100mcg", "form": "Tab"},
    {"brand": "Neo-Mercazole", "generic": "Carbimazole", "strength": "5mg", "form": "Tab"},
    # GI / PPI / Antiemetics
    {"brand": "Nexum", "generic": "Esomeprazole", "strength": "40mg", "form": "Cap"},
    {"brand": "Esoral", "generic": "Esomeprazole", "strength": "40mg", "form": "Cap"},
    {"brand": "Seclo", "generic": "Omeprazole", "strength": "40mg", "form": "Cap"},
    {"brand": "Losectil", "generic": "Omeprazole", "strength": "40mg", "form": "Cap"},
    {"brand": "Finix", "generic": "Rabeprazole", "strength": "10mg", "form": "Tab"},
    {"brand": "Acifix", "generic": "Rabeprazole", "strength": "20mg", "form": "Tab"},
    {"brand": "Xeldrin", "generic": "Dexlansoprazole", "strength": "60mg", "form": "Cap"},
    {"brand": "Vono", "generic": "Vonoprazan", "strength": "20mg", "form": "Tab"},
    {"brand": "Famotack", "generic": "Famotidine", "strength": "20mg", "form": "Tab"},
    {"brand": "Emistat", "generic": "Ondansetron", "strength": "8mg", "form": "Tab"},
    {"brand": "Osetron", "generic": "Ondansetron", "strength": "4mg", "form": "Tab"},
    {"brand": "Emeren", "generic": "Ondansetron", "strength": "8mg", "form": "Tab"},
    {"brand": "Flacol", "generic": "Simethicone", "strength": "40mg", "form": "Tab"},
    {"brand": "Meverine", "generic": "Mebeverine", "strength": "135mg", "form": "Tab"},
    {"brand": "Avolac", "generic": "Lactulose", "strength": "200ml", "form": "Syrup"},
    {"brand": "Duphalac", "generic": "Lactulose", "strength": "200ml", "form": "Syrup"},
    {"brand": "Dulcolax", "generic": "Bisacodyl", "strength": "5mg", "form": "Tab"},
    {"brand": "Imotil", "generic": "Loperamide", "strength": "2mg", "form": "Cap"},
    {"brand": "Ursol", "generic": "Ursodeoxycholic Acid", "strength": "300mg", "form": "Tab"},
    {"brand": "Rifax", "generic": "Rifaximin", "strength": "550mg", "form": "Tab"},
    {"brand": "Don-A", "generic": "Domperidone", "strength": "10mg", "form": "Tab"},
    # Antibiotics / Antivirals
    {"brand": "Tridosil", "generic": "Azithromycin", "strength": "500mg", "form": "Tab"},
    {"brand": "Zimax Susp", "generic": "Azithromycin", "strength": "200mg/5ml", "form": "Susp"},
    {"brand": "Cef-3", "generic": "Cefixime", "strength": "400mg", "form": "Cap"},
    {"brand": "Cef-3 DS", "generic": "Cefixime", "strength": "100mg/5ml", "form": "Susp"},
    {"brand": "Denvar", "generic": "Cefixime", "strength": "200mg", "form": "Cap"},
    {"brand": "Zinnat", "generic": "Cefuroxime", "strength": "250mg", "form": "Tab"},
    {"brand": "Kilbac", "generic": "Cefuroxime", "strength": "500mg", "form": "Tab"},
    {"brand": "Kilbac Plus", "generic": "Cefuroxime + Clavulanic Acid", "strength": "500mg", "form": "Tab"},
    {"brand": "Cefotil", "generic": "Cefuroxime", "strength": "500mg", "form": "Tab"},
    {"brand": "Cefotil Plus", "generic": "Cefuroxime + Clavulanic Acid", "strength": "500mg", "form": "Tab"},
    {"brand": "Vanprox", "generic": "Cefpodoxime", "strength": "200mg", "form": "Tab"},
    {"brand": "Lebac", "generic": "Cephradine", "strength": "500mg", "form": "Cap"},
    {"brand": "Oricef", "generic": "Ceftriaxone", "strength": "1g", "form": "Inj"},
    {"brand": "Ceftron", "generic": "Ceftriaxone", "strength": "1g", "form": "Inj"},
    {"brand": "Moxacil", "generic": "Amoxicillin", "strength": "500mg", "form": "Cap"},
    {"brand": "Moxaclav", "generic": "Amoxicillin + Clavulanic Acid", "strength": "1g", "form": "Tab"},
    {"brand": "Fluclox", "generic": "Flucloxacillin", "strength": "500mg", "form": "Cap"},
    {"brand": "Ciprocin", "generic": "Ciprofloxacin", "strength": "250mg", "form": "Tab"},
    {"brand": "Neoflox", "generic": "Ciprofloxacin", "strength": "500mg", "form": "Tab"},
    {"brand": "Levoxin", "generic": "Levofloxacin", "strength": "500mg", "form": "Tab"},
    {"brand": "Levoking", "generic": "Levofloxacin", "strength": "500mg", "form": "Tab"},
    {"brand": "Optimox", "generic": "Moxifloxacin", "strength": "400mg", "form": "Tab"},
    {"brand": "Doxicap", "generic": "Doxycycline", "strength": "100mg", "form": "Cap"},
    {"brand": "Klaricid", "generic": "Clarithromycin", "strength": "500mg", "form": "Tab"},
    {"brand": "Flugal", "generic": "Fluconazole", "strength": "150mg", "form": "Cap"},
    {"brand": "Flugal", "generic": "Fluconazole", "strength": "50mg", "form": "Cap"},
    {"brand": "Omastin", "generic": "Fluconazole", "strength": "150mg", "form": "Cap"},
    {"brand": "Virux", "generic": "Acyclovir", "strength": "400mg", "form": "Tab"},
    {"brand": "Zox", "generic": "Nitazoxanide", "strength": "500mg", "form": "Tab"},
    {"brand": "Almex", "generic": "Albendazole", "strength": "400mg", "form": "Tab"},
    # Respiratory / Asthma
    {"brand": "Monas", "generic": "Montelukast", "strength": "4mg", "form": "Tab"},
    {"brand": "Monas", "generic": "Montelukast", "strength": "5mg", "form": "Tab"},
    {"brand": "Provair", "generic": "Montelukast", "strength": "10mg", "form": "Tab"},
    {"brand": "Fexo", "generic": "Fexofenadine", "strength": "60mg", "form": "Tab"},
    {"brand": "Fenadin", "generic": "Fexofenadine", "strength": "120mg", "form": "Tab"},
    {"brand": "Neolor", "generic": "Desloratadine", "strength": "5mg", "form": "Tab"},
    {"brand": "Rupa", "generic": "Rupatadine", "strength": "10mg", "form": "Tab"},
    {"brand": "Ebatin", "generic": "Ebastine", "strength": "10mg", "form": "Tab"},
    {"brand": "Bilastin", "generic": "Bilastine", "strength": "20mg", "form": "Tab"},
    {"brand": "Alcet", "generic": "Levocetirizine", "strength": "5mg", "form": "Tab"},
    {"brand": "Sultolin", "generic": "Salbutamol", "strength": "100mcg", "form": "Inhaler"},
    {"brand": "Azmasol", "generic": "Salbutamol", "strength": "100mcg", "form": "Inhaler"},
    {"brand": "Windel Plus", "generic": "Salbutamol + Ipratropium", "strength": "2.5mg+0.5mg", "form": "NebSol"},
    {"brand": "Budicort", "generic": "Budesonide", "strength": "200mcg", "form": "Inhaler"},
    {"brand": "Seretide", "generic": "Salmeterol + Fluticasone", "strength": "25/250mcg", "form": "Inhaler"},
    {"brand": "Budeform", "generic": "Budesonide + Formoterol", "strength": "200/6mcg", "form": "Inhaler"},
    {"brand": "Flixonase", "generic": "Fluticasone Propionate", "strength": "50mcg", "form": "NasalSpray"},
    {"brand": "Doxiva", "generic": "Doxofylline", "strength": "400mg", "form": "Tab"},
    {"brand": "Ambrox", "generic": "Ambroxol", "strength": "30mg", "form": "Tab"},
    {"brand": "Mucospel", "generic": "Bromhexine", "strength": "8mg", "form": "Tab"},
    {"brand": "Oradexon", "generic": "Dexamethasone", "strength": "0.5mg", "form": "Tab"},
    {"brand": "Cortan", "generic": "Prednisolone", "strength": "5mg", "form": "Tab"},
    # Pediatrics
    {"brand": "Napa Drop", "generic": "Paracetamol", "strength": "80mg/ml", "form": "Drop"},
    {"brand": "Ace Syrup", "generic": "Paracetamol", "strength": "120mg/5ml", "form": "Syrup"},
    {"brand": "Ace Drop", "generic": "Paracetamol", "strength": "80mg/ml", "form": "Drop"},
    {"brand": "Baby Zinc", "generic": "Zinc Sulfate", "strength": "10mg/5ml", "form": "Syrup"},
    {"brand": "Zis", "generic": "Zinc Sulfate", "strength": "20mg/5ml", "form": "Syrup"},
    {"brand": "Alatrol Syrup", "generic": "Cetirizine", "strength": "5mg/5ml", "form": "Syrup"},
    {"brand": "Deslor Syrup", "generic": "Desloratadine", "strength": "2.5mg/5ml", "form": "Syrup"},
    {"brand": "Brodil Syrup", "generic": "Salbutamol", "strength": "2mg/5ml", "form": "Syrup"},
    {"brand": "Tofen Syrup", "generic": "Ketotifen", "strength": "1mg/5ml", "form": "Syrup"},
    {"brand": "Moxacil Susp", "generic": "Amoxicillin", "strength": "125mg/5ml", "form": "Susp"},
    {"brand": "Moxaclav Susp", "generic": "Amoxicillin + Clavulanic Acid", "strength": "156mg/5ml", "form": "Susp"},
    {"brand": "Zinnat Susp", "generic": "Cefuroxime", "strength": "125mg/5ml", "form": "Susp"},
    {"brand": "Nystat Drop", "generic": "Nystatin", "strength": "100000IU/ml", "form": "Drop"},
    {"brand": "Pedicon", "generic": "Simethicone", "strength": "67mg/ml", "form": "Drop"},
    {"brand": "Fexo Susp", "generic": "Fexofenadine", "strength": "30mg/5ml", "form": "Susp"},
    {"brand": "Ambrox Syrup", "generic": "Ambroxol", "strength": "15mg/5ml", "form": "Syrup"},
    # Dermatology
    {"brand": "Fucidin", "generic": "Fusidic Acid", "strength": "2%", "form": "Cream"},
    {"brand": "Betnovate-N", "generic": "Betamethasone + Neomycin", "strength": "0.1%+0.5%", "form": "Cream"},
    {"brand": "Dermovate", "generic": "Clobetasol Propionate", "strength": "0.05%", "form": "Cream"},
    {"brand": "Pevisone", "generic": "Econazole + Triamcinolone", "strength": "1%+0.1%", "form": "Cream"},
    {"brand": "Fungidal HC", "generic": "Miconazole + Hydrocortisone", "strength": "2%+1%", "form": "Cream"},
    {"brand": "Clotrim", "generic": "Clotrimazole", "strength": "1%", "form": "Cream"},
    {"brand": "Nizoder", "generic": "Ketoconazole", "strength": "2%", "form": "Shampoo"},
    {"brand": "Scabex", "generic": "Permethrin", "strength": "5%", "form": "Cream"},
    {"brand": "Tacrol", "generic": "Tacrolimus", "strength": "0.1%", "form": "Ointment"},
    {"brand": "Adapen", "generic": "Adapalene", "strength": "0.1%", "form": "Gel"},
    {"brand": "Clindex", "generic": "Clindamycin", "strength": "1%", "form": "Gel"},
    {"brand": "Burnsil", "generic": "Silver Sulfadiazine", "strength": "1%", "form": "Cream"},
    # Neurology / Psychiatry
    {"brand": "Rivotril", "generic": "Clonazepam", "strength": "2mg", "form": "Tab"},
    {"brand": "Epitra", "generic": "Clonazepam", "strength": "0.5mg", "form": "Tab"},
    {"brand": "Pase", "generic": "Clonazepam", "strength": "0.5mg", "form": "Tab"},
    {"brand": "Sedil", "generic": "Diazepam", "strength": "5mg", "form": "Tab"},
    {"brand": "Laxyl", "generic": "Bromazepam", "strength": "3mg", "form": "Tab"},
    {"brand": "Alprox", "generic": "Alprazolam", "strength": "0.5mg", "form": "Tab"},
    {"brand": "Loravan", "generic": "Lorazepam", "strength": "1mg", "form": "Tab"},
    {"brand": "Feliz", "generic": "Escitalopram", "strength": "10mg", "form": "Tab"},
    {"brand": "Seralin", "generic": "Sertraline", "strength": "50mg", "form": "Tab"},
    {"brand": "Tryptin", "generic": "Amitriptyline", "strength": "10mg", "form": "Tab"},
    {"brand": "Tryptin", "generic": "Amitriptyline", "strength": "25mg", "form": "Tab"},
    {"brand": "Pregaba", "generic": "Pregabalin", "strength": "75mg", "form": "Cap"},
    {"brand": "Gabapen", "generic": "Gabapentin", "strength": "300mg", "form": "Cap"},
    {"brand": "Levitam", "generic": "Levetiracetam", "strength": "500mg", "form": "Tab"},
    {"brand": "Valex CR", "generic": "Sodium Valproate", "strength": "500mg", "form": "Tab"},
    {"brand": "Tegretol", "generic": "Carbamazepine", "strength": "200mg", "form": "Tab"},
    {"brand": "Flunazin", "generic": "Flunarizine", "strength": "5mg", "form": "Tab"},
    {"brand": "Vertin", "generic": "Betahistine", "strength": "16mg", "form": "Tab"},
    {"brand": "Stugeron", "generic": "Cinnarizine", "strength": "25mg", "form": "Tab"},
    {"brand": "Somazina", "generic": "Citicoline", "strength": "500mg", "form": "Tab"},
    # ENT / Ophthalmology
    {"brand": "Antazol", "generic": "Xylometazoline", "strength": "0.1%", "form": "NasalDrop"},
    {"brand": "Afrin", "generic": "Oxymetazoline", "strength": "0.05%", "form": "NasalSpray"},
    {"brand": "Nasamist", "generic": "Sodium Chloride", "strength": "0.9%", "form": "NasalSpray"},
    {"brand": "Moxiquin", "generic": "Moxifloxacin", "strength": "0.5%", "form": "EyeDrop"},
    {"brand": "Vigamox", "generic": "Moxifloxacin", "strength": "0.5%", "form": "EyeDrop"},
    {"brand": "Tobrex", "generic": "Tobramycin", "strength": "0.3%", "form": "EyeDrop"},
    {"brand": "Tobradex", "generic": "Tobramycin + Dexamethasone", "strength": "0.3%+0.1%", "form": "EyeDrop"},
    {"brand": "Refresh Tears", "generic": "Carboxymethylcellulose", "strength": "0.5%", "form": "EyeDrop"},
    {"brand": "Olopat", "generic": "Olopatadine", "strength": "0.1%", "form": "EyeDrop"},
    {"brand": "Timol", "generic": "Timolol", "strength": "0.5%", "form": "EyeDrop"},
    {"brand": "Candibiotic", "generic": "Chloramphenicol + Beclomethasone + Clotrimazole", "strength": "5ml", "form": "EarDrop"},
    # Pain / Ortho / NSAIDs
    {"brand": "Naprosyn Plus", "generic": "Naproxen + Esomeprazole", "strength": "500/20mg", "form": "Tab"},
    {"brand": "Naxen", "generic": "Naproxen", "strength": "500mg", "form": "Tab"},
    {"brand": "Etorix", "generic": "Etoricoxib", "strength": "60mg", "form": "Tab"},
    {"brand": "Etorix", "generic": "Etoricoxib", "strength": "90mg", "form": "Tab"},
    {"brand": "Etorix", "generic": "Etoricoxib", "strength": "120mg", "form": "Tab"},
    {"brand": "Inflam", "generic": "Ibuprofen", "strength": "400mg", "form": "Tab"},
    {"brand": "Anadol", "generic": "Tramadol", "strength": "50mg", "form": "Cap"},
    {"brand": "Myolax", "generic": "Tolperisone", "strength": "50mg", "form": "Tab"},
    {"brand": "Sirdalud", "generic": "Tizanidine", "strength": "2mg", "form": "Tab"},
    {"brand": "Baclof", "generic": "Baclofen", "strength": "10mg", "form": "Tab"},
    {"brand": "Eperison", "generic": "Eperisone", "strength": "50mg", "form": "Tab"},
    {"brand": "Febux", "generic": "Febuxostat", "strength": "40mg", "form": "Tab"},
    {"brand": "Zyloric", "generic": "Allopurinol", "strength": "100mg", "form": "Tab"},
    {"brand": "Cartilax", "generic": "Glucosamine + Chondroitin", "strength": "750+600mg", "form": "Tab"},
    # Urology / Renal
    {"brand": "Tamsulin", "generic": "Tamsulosin", "strength": "0.4mg", "form": "Cap"},
    {"brand": "Avodart", "generic": "Dutasteride", "strength": "0.5mg", "form": "Cap"},
    {"brand": "Finas", "generic": "Finasteride", "strength": "5mg", "form": "Tab"},
    {"brand": "Xatral", "generic": "Alfuzosin", "strength": "10mg", "form": "Tab"},
    {"brand": "Betmiga", "generic": "Mirabegron", "strength": "50mg", "form": "Tab"},
    {"brand": "Vesicare", "generic": "Solifenacin", "strength": "5mg", "form": "Tab"},
    {"brand": "Citralka", "generic": "Disodium Hydrogen Citrate", "strength": "1.4g/5ml", "form": "Syrup"},
    {"brand": "Ketosteril", "generic": "Ketoanalogues of Amino Acids", "strength": "Standard", "form": "Tab"},
    {"brand": "Silden", "generic": "Sildenafil", "strength": "50mg", "form": "Tab"},
    {"brand": "Tada", "generic": "Tadalafil", "strength": "20mg", "form": "Tab"},
    # Gynecology / Iron
    {"brand": "Irofol", "generic": "Iron + Folic Acid", "strength": "150mg+0.5mg", "form": "Cap"},
    {"brand": "Fefol-CI", "generic": "Carbonyl Iron + Folic Acid + Zinc", "strength": "Standard", "form": "Cap"},
    {"brand": "IFAD", "generic": "Iron + Folic Acid + Zinc", "strength": "Standard", "form": "Cap"},
    {"brand": "Xamic", "generic": "Tranexamic Acid", "strength": "500mg", "form": "Tab"},
    {"brand": "Normens", "generic": "Norethisterone", "strength": "5mg", "form": "Tab"},
    {"brand": "Duphaston", "generic": "Dydrogesterone", "strength": "10mg", "form": "Tab"},
    {"brand": "Microgest", "generic": "Progesterone", "strength": "200mg", "form": "Cap"},
    {"brand": "Letrol", "generic": "Letrozole", "strength": "2.5mg", "form": "Tab"},
    {"brand": "Cytomis", "generic": "Misoprostol", "strength": "200mcg", "form": "Tab"},
    # Vitamins / Minerals
    {"brand": "D-Rise", "generic": "Cholecalciferol", "strength": "40000IU", "form": "Cap"},
    {"brand": "Osteo-D", "generic": "Calcium + Vitamin D3", "strength": "500mg+200IU", "form": "Tab"},
    {"brand": "Coralcal-DX", "generic": "Calcium + Vitamin D3", "strength": "600mg+400IU", "form": "Tab"},
    {"brand": "Calbo-D Forte", "generic": "Calcium + Vitamin D3", "strength": "500mg+400IU", "form": "Tab"},
    {"brand": "Bicozin", "generic": "Vitamin B-Complex + Zinc", "strength": "200ml", "form": "Syrup"},
    {"brand": "B-50 Forte", "generic": "Vitamin B-Complex", "strength": "Standard", "form": "Tab"},
    {"brand": "Becozinc", "generic": "Vitamin B-Complex + Zinc", "strength": "Standard", "form": "Cap"},
    {"brand": "Aristovit-X", "generic": "Multivitamin + Zinc", "strength": "Standard", "form": "Tab"},
    {"brand": "E-Cap", "generic": "Vitamin E", "strength": "400IU", "form": "Cap"},
    {"brand": "Methycobal", "generic": "Mecobalamin", "strength": "500mcg", "form": "Tab"},
    {"brand": "Folison", "generic": "Folic Acid", "strength": "5mg", "form": "Tab"},
    {"brand": "Eskim", "generic": "Omega-3 Fatty Acid", "strength": "1000mg", "form": "Cap"},
)

BD_MEDICINE_CATEGORIES: dict[str, str] = {
    # Pain / Ortho / NSAIDs
    "Napa": "Pain / Ortho / NSAIDs",
    "Napa Extra": "Pain / Ortho / NSAIDs",
    "Napa Extend": "Pain / Ortho / NSAIDs",
    "Ace": "Pain / Ortho / NSAIDs",
    "Ace Plus": "Pain / Ortho / NSAIDs",
    "Renova": "Pain / Ortho / NSAIDs",
    "Tamen": "Pain / Ortho / NSAIDs",
    "Rolac": "Pain / Ortho / NSAIDs",
    "Naprosyn": "Pain / Ortho / NSAIDs",
    "Naprosyn Plus": "Pain / Ortho / NSAIDs",
    "Naxen": "Pain / Ortho / NSAIDs",
    "Acelon": "Pain / Ortho / NSAIDs",
    "Flexi": "Pain / Ortho / NSAIDs",
    "Clofenac": "Pain / Ortho / NSAIDs",
    "Etorix": "Pain / Ortho / NSAIDs",
    "Inflam": "Pain / Ortho / NSAIDs",
    "Anadol": "Pain / Ortho / NSAIDs",
    "Myolax": "Pain / Ortho / NSAIDs",
    "Sirdalud": "Pain / Ortho / NSAIDs",
    "Baclof": "Pain / Ortho / NSAIDs",
    "Eperison": "Pain / Ortho / NSAIDs",
    "Febux": "Pain / Ortho / NSAIDs",
    "Zyloric": "Pain / Ortho / NSAIDs",
    "Cartilax": "Pain / Ortho / NSAIDs",
    # GI / PPI / Antiemetics
    "Sergel": "GI / PPI / Antiemetics",
    "Maxpro": "GI / PPI / Antiemetics",
    "Nexum": "GI / PPI / Antiemetics",
    "Esoral": "GI / PPI / Antiemetics",
    "Seclo": "GI / PPI / Antiemetics",
    "Losectil": "GI / PPI / Antiemetics",
    "Pantonix": "GI / PPI / Antiemetics",
    "Finix": "GI / PPI / Antiemetics",
    "Acifix": "GI / PPI / Antiemetics",
    "Xeldrin": "GI / PPI / Antiemetics",
    "Vono": "GI / PPI / Antiemetics",
    "Famotack": "GI / PPI / Antiemetics",
    "Entacyd Plus": "GI / PPI / Antiemetics",
    "Gavisol": "GI / PPI / Antiemetics",
    "Deflux": "GI / PPI / Antiemetics",
    "Omidon": "GI / PPI / Antiemetics",
    "Motigut": "GI / PPI / Antiemetics",
    "Don-A": "GI / PPI / Antiemetics",
    "Algin": "GI / PPI / Antiemetics",
    "Visceralgin": "GI / PPI / Antiemetics",
    "Hysomide": "GI / PPI / Antiemetics",
    "Emistat": "GI / PPI / Antiemetics",
    "Osetron": "GI / PPI / Antiemetics",
    "Emeren": "GI / PPI / Antiemetics",
    "Flacol": "GI / PPI / Antiemetics",
    "Meverine": "GI / PPI / Antiemetics",
    "Avolac": "GI / PPI / Antiemetics",
    "Duphalac": "GI / PPI / Antiemetics",
    "Dulcolax": "GI / PPI / Antiemetics",
    "Imotil": "GI / PPI / Antiemetics",
    "Ursol": "GI / PPI / Antiemetics",
    "Rifax": "GI / PPI / Antiemetics",
    # Respiratory / Asthma
    "Monas": "Respiratory / Asthma",
    "Montair": "Respiratory / Asthma",
    "M-Kast": "Respiratory / Asthma",
    "Provair": "Respiratory / Asthma",
    "Fexo": "Respiratory / Asthma",
    "Fenadin": "Respiratory / Asthma",
    "Alatrol": "Respiratory / Asthma",
    "Histacin": "Respiratory / Asthma",
    "Deslor": "Respiratory / Asthma",
    "Neolor": "Respiratory / Asthma",
    "Rupada": "Respiratory / Asthma",
    "Rupa": "Respiratory / Asthma",
    "Ebatin": "Respiratory / Asthma",
    "Bilastin": "Respiratory / Asthma",
    "Alcet": "Respiratory / Asthma",
    "Tofen": "Respiratory / Asthma",
    "Brodil": "Respiratory / Asthma",
    "Doxiva": "Respiratory / Asthma",
    "Adryl": "Respiratory / Asthma",
    "Tuska": "Respiratory / Asthma",
    "Sultolin": "Respiratory / Asthma",
    "Azmasol": "Respiratory / Asthma",
    "Windel Plus": "Respiratory / Asthma",
    "Budicort": "Respiratory / Asthma",
    "Seretide": "Respiratory / Asthma",
    "Budeform": "Respiratory / Asthma",
    "Flixonase": "Respiratory / Asthma",
    "Ambrox": "Respiratory / Asthma",
    "Mucospel": "Respiratory / Asthma",
    "Oradexon": "Respiratory / Asthma",
    "Cortan": "Respiratory / Asthma",
    # Antibiotics / Antivirals
    "Azith": "Antibiotics / Antivirals",
    "Zimax": "Antibiotics / Antivirals",
    "Zimax Susp": "Antibiotics / Antivirals",
    "Azithromycin": "Antibiotics / Antivirals",
    "Tridosil": "Antibiotics / Antivirals",
    "Fimoxyl": "Antibiotics / Antivirals",
    "Moxacil": "Antibiotics / Antivirals",
    "Moxaclav": "Antibiotics / Antivirals",
    "Fluclox": "Antibiotics / Antivirals",
    "Ciprocin": "Antibiotics / Antivirals",
    "Neoflox": "Antibiotics / Antivirals",
    "Levoxin": "Antibiotics / Antivirals",
    "Levoking": "Antibiotics / Antivirals",
    "Optimox": "Antibiotics / Antivirals",
    "Cef-3": "Antibiotics / Antivirals",
    "Cef-3 DS": "Antibiotics / Antivirals",
    "Denvar": "Antibiotics / Antivirals",
    "Zinnat": "Antibiotics / Antivirals",
    "Kilbac": "Antibiotics / Antivirals",
    "Kilbac Plus": "Antibiotics / Antivirals",
    "Cefotil": "Antibiotics / Antivirals",
    "Cefotil Plus": "Antibiotics / Antivirals",
    "Vanprox": "Antibiotics / Antivirals",
    "Lebac": "Antibiotics / Antivirals",
    "Oricef": "Antibiotics / Antivirals",
    "Ceftron": "Antibiotics / Antivirals",
    "Flagyl": "Antibiotics / Antivirals",
    "Amodis": "Antibiotics / Antivirals",
    "Bactrim DS": "Antibiotics / Antivirals",
    "Doxicap": "Antibiotics / Antivirals",
    "Klaricid": "Antibiotics / Antivirals",
    "Flugal": "Antibiotics / Antivirals",
    "Omastin": "Antibiotics / Antivirals",
    "Virux": "Antibiotics / Antivirals",
    "Zox": "Antibiotics / Antivirals",
    "Almex": "Antibiotics / Antivirals",
    # Cardiology / Hypertension
    "Amdocal": "Cardiology / Hypertension",
    "Camlodin": "Cardiology / Hypertension",
    "Amlopin": "Cardiology / Hypertension",
    "Amdocal Plus": "Cardiology / Hypertension",
    "Bizoran": "Cardiology / Hypertension",
    "Osartil": "Cardiology / Hypertension",
    "Osartil Plus": "Cardiology / Hypertension",
    "Losardil": "Cardiology / Hypertension",
    "Olmesan": "Cardiology / Hypertension",
    "Olmesan Plus": "Cardiology / Hypertension",
    "Telma": "Cardiology / Hypertension",
    "Telsartan": "Cardiology / Hypertension",
    "Camlosart": "Cardiology / Hypertension",
    "Diovan": "Cardiology / Hypertension",
    "Concor": "Cardiology / Hypertension",
    "Bislol": "Cardiology / Hypertension",
    "Tenormin": "Cardiology / Hypertension",
    "Indever": "Cardiology / Hypertension",
    "Carvista": "Cardiology / Hypertension",
    "Nebita": "Cardiology / Hypertension",
    "Ramoril": "Cardiology / Hypertension",
    "Atorva": "Cardiology / Hypertension",
    "Tiginor": "Cardiology / Hypertension",
    "Rosuva": "Cardiology / Hypertension",
    "Rovast": "Cardiology / Hypertension",
    "Ecosprin": "Cardiology / Hypertension",
    "Carva": "Cardiology / Hypertension",
    "Clopid": "Cardiology / Hypertension",
    "Anclog": "Cardiology / Hypertension",
    "Lasix": "Cardiology / Hypertension",
    "Fusid": "Cardiology / Hypertension",
    "Frulac": "Cardiology / Hypertension",
    "Edemid": "Cardiology / Hypertension",
    "Nitrocard SR": "Cardiology / Hypertension",
    "Nitromint": "Cardiology / Hypertension",
    "Vastarel MR": "Cardiology / Hypertension",
    "Metacard MR": "Cardiology / Hypertension",
    "Centoxin": "Cardiology / Hypertension",
    "Sermion": "Cardiology / Hypertension",
    # Diabetes / Endocrinology
    "Comet": "Diabetes / Endocrinology",
    "Comet XR": "Diabetes / Endocrinology",
    "Glucophage": "Diabetes / Endocrinology",
    "Diamicron MR": "Diabetes / Endocrinology",
    "Consucon": "Diabetes / Endocrinology",
    "Amaryl": "Diabetes / Endocrinology",
    "Secrin": "Diabetes / Endocrinology",
    "Januvia": "Diabetes / Endocrinology",
    "Janumet": "Diabetes / Endocrinology",
    "Silinor": "Diabetes / Endocrinology",
    "Silinor M": "Diabetes / Endocrinology",
    "Linatab": "Diabetes / Endocrinology",
    "Linatab M": "Diabetes / Endocrinology",
    "Lino": "Diabetes / Endocrinology",
    "Galvus": "Diabetes / Endocrinology",
    "Galvus Met": "Diabetes / Endocrinology",
    "Viglip": "Diabetes / Endocrinology",
    "Empa": "Diabetes / Endocrinology",
    "Empa M": "Diabetes / Endocrinology",
    "Jardiance": "Diabetes / Endocrinology",
    "Forxiga": "Diabetes / Endocrinology",
    "Dapazin": "Diabetes / Endocrinology",
    "Mixtard 30": "Diabetes / Endocrinology",
    "Lantus": "Diabetes / Endocrinology",
    "NovoRapid": "Diabetes / Endocrinology",
    "Pioglit": "Diabetes / Endocrinology",
    "Thyrox": "Diabetes / Endocrinology",
    "Neo-Mercazole": "Diabetes / Endocrinology",
    # Pediatrics
    "Napa Syrup": "Pediatrics",
    "Napa Drop": "Pediatrics",
    "Ace Syrup": "Pediatrics",
    "Ace Drop": "Pediatrics",
    "Orsaline-N": "Pediatrics",
    "Baby Zinc": "Pediatrics",
    "Zis": "Pediatrics",
    "Alatrol Syrup": "Pediatrics",
    "Deslor Syrup": "Pediatrics",
    "Brodil Syrup": "Pediatrics",
    "Tofen Syrup": "Pediatrics",
    "Moxacil Susp": "Pediatrics",
    "Moxaclav Susp": "Pediatrics",
    "Zinnat Susp": "Pediatrics",
    "Nystat Drop": "Pediatrics",
    "Pedicon": "Pediatrics",
    "Fexo Susp": "Pediatrics",
    "Ambrox Syrup": "Pediatrics",
    # Dermatology
    "Bactrocin": "Dermatology",
    "Fucidin": "Dermatology",
    "Betnovate-N": "Dermatology",
    "Dermovate": "Dermatology",
    "Pevisone": "Dermatology",
    "Fungidal HC": "Dermatology",
    "Clotrim": "Dermatology",
    "Nizoder": "Dermatology",
    "Scabex": "Dermatology",
    "Tacrol": "Dermatology",
    "Adapen": "Dermatology",
    "Clindex": "Dermatology",
    "Burnsil": "Dermatology",
    # Neurology / Psychiatry
    "Rivotril": "Neurology / Psychiatry",
    "Epitra": "Neurology / Psychiatry",
    "Pase": "Neurology / Psychiatry",
    "Sedil": "Neurology / Psychiatry",
    "Laxyl": "Neurology / Psychiatry",
    "Alprox": "Neurology / Psychiatry",
    "Loravan": "Neurology / Psychiatry",
    "Feliz": "Neurology / Psychiatry",
    "Seralin": "Neurology / Psychiatry",
    "Tryptin": "Neurology / Psychiatry",
    "Pregaba": "Neurology / Psychiatry",
    "Gabapen": "Neurology / Psychiatry",
    "Levitam": "Neurology / Psychiatry",
    "Valex CR": "Neurology / Psychiatry",
    "Tegretol": "Neurology / Psychiatry",
    "Tufnil": "Neurology / Psychiatry",
    "Flunazin": "Neurology / Psychiatry",
    "Vertin": "Neurology / Psychiatry",
    "Stugeron": "Neurology / Psychiatry",
    "Somazina": "Neurology / Psychiatry",
    # ENT / Ophthalmology
    "Antazol": "ENT / Ophthalmology",
    "Afrin": "ENT / Ophthalmology",
    "Nasamist": "ENT / Ophthalmology",
    "Moxiquin": "ENT / Ophthalmology",
    "Vigamox": "ENT / Ophthalmology",
    "Tobrex": "ENT / Ophthalmology",
    "Tobradex": "ENT / Ophthalmology",
    "Refresh Tears": "ENT / Ophthalmology",
    "Olopat": "ENT / Ophthalmology",
    "Timol": "ENT / Ophthalmology",
    "Candibiotic": "ENT / Ophthalmology",
    # Urology / Renal
    "Uromax": "Urology / Renal",
    "Tamsulin": "Urology / Renal",
    "Avodart": "Urology / Renal",
    "Finas": "Urology / Renal",
    "Xatral": "Urology / Renal",
    "Betmiga": "Urology / Renal",
    "Vesicare": "Urology / Renal",
    "Citralka": "Urology / Renal",
    "Ketosteril": "Urology / Renal",
    "Silden": "Urology / Renal",
    "Tada": "Urology / Renal",
    # Gynecology / Iron
    "Irofol": "Gynecology / Iron",
    "Fefol-CI": "Gynecology / Iron",
    "IFAD": "Gynecology / Iron",
    "Xamic": "Gynecology / Iron",
    "Normens": "Gynecology / Iron",
    "Duphaston": "Gynecology / Iron",
    "Microgest": "Gynecology / Iron",
    "Letrol": "Gynecology / Iron",
    "Cytomis": "Gynecology / Iron",
    # Vitamins / Minerals
    "Ceevit": "Vitamins / Minerals",
    "Neuro-B": "Vitamins / Minerals",
    "Neobion": "Vitamins / Minerals",
    "Coralcal-D": "Vitamins / Minerals",
    "Calbo-D": "Vitamins / Minerals",
    "D-Rise": "Vitamins / Minerals",
    "Filwel Gold": "Vitamins / Minerals",
    "Bextram Gold": "Vitamins / Minerals",
    "Xinc": "Vitamins / Minerals",
    "Folic Acid": "Vitamins / Minerals",
    "Maxbon": "Vitamins / Minerals",
    "Osteo-D": "Vitamins / Minerals",
    "Coralcal-DX": "Vitamins / Minerals",
    "Calbo-D Forte": "Vitamins / Minerals",
    "Bicozin": "Vitamins / Minerals",
    "B-50 Forte": "Vitamins / Minerals",
    "Becozinc": "Vitamins / Minerals",
    "Aristovit-X": "Vitamins / Minerals",
    "E-Cap": "Vitamins / Minerals",
    "Methycobal": "Vitamins / Minerals",
    "Folison": "Vitamins / Minerals",
    "Eskim": "Vitamins / Minerals",
}

BD_DOSAGE_PATTERNS: tuple[str, ...] = (
    "1+0+1",
    "1+0+0",
    "0+0+1",
    "1+1+1",
    "0+1+0",
    "১+০+১",
    "১+০+০",
    "০+০+১",
)

BD_TIMINGS: tuple[str, ...] = (
    "খাওয়ার আগে",
    "খাওয়ার পর",
    "খালি পেটে",
    "রাতে ঘুমানোর আগে",
)

BD_DURATIONS: tuple[str, ...] = ("৫ দিন", "৭ দিন", "১০ দিন", "১৪ দিন", "১ মাস", "চলবে")

_DOSAGE_TO_SPOKEN = {
    "1+0+1": "সকালে ১টি ও রাতে ১টি",
    "1+0+0": "সকালে ১টি",
    "0+0+1": "রাতে ১টি",
    "1+1+1": "সকাল, দুপুর ও রাতে ১টি করে",
    "0+1+0": "দুপুরে ১টি",
    "১+০+১": "সকালে ১টি ও রাতে ১টি",
    "১+০+০": "সকালে ১টি",
    "০+০+১": "রাতে ১টি",
    "১+১+১": "সকাল, দুপুর ও রাতে ১টি করে",
    "০+১+০": "দুপুরে ১টি",
}

_BN_DIGIT_TR = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def verify_and_ground_medicine(raw_name: str) -> dict[str, Any]:
    """Fuzzy-match an OCR'd medicine string against the Bangladesh DGDA/MedEx catalog."""
    q = " ".join(str(raw_name or "").strip().split())
    if not q:
        return {"matched": False, "confidence": 0.0, "query": q, "entry": None}
    q_low = q.lower()
    best_score = -1.0
    best_entry: dict[str, str] | None = None
    for entry in BD_MEDICINES:
        brand = entry["brand"].lower()
        combo = f"{entry['brand']} {entry['strength']}".lower()
        s1 = SequenceMatcher(None, q_low, brand).ratio()
        s2 = SequenceMatcher(None, q_low, combo).ratio()
        bonus = 0.15 if brand in q_low or q_low in combo else 0.0
        score = min(1.0, max(s1, s2) + bonus)
        if score > best_score:
            best_score = score
            best_entry = dict(entry)
    return {
        "matched": bool(best_entry is not None and best_score >= 0.62),
        "confidence": round(max(0.0, best_score), 4),
        "query": q,
        "entry": best_entry,
    }


def _dosage_to_bangla(dosage: str) -> str:
    clean = " ".join(str(dosage or "").strip().split())
    if clean in _DOSAGE_TO_SPOKEN:
        return _DOSAGE_TO_SPOKEN[clean]
    ascii_d = clean.translate(_BN_DIGIT_TR)
    if ascii_d in _DOSAGE_TO_SPOKEN:
        return _DOSAGE_TO_SPOKEN[ascii_d]
    return clean


def schedule_to_spoken_bangla(medicines: list[dict[str, Any]]) -> str:
    """Convert structured prescription medicine items into clear spoken Bangladeshi Bangla."""
    if not medicines:
        return "কোনো ওষুধের তালিকা পাওয়া যায়নি। ডাক্তারের পরামর্শ অনুযায়ী ওষুধ খাবেন।"
    lines: list[str] = []
    for idx, item in enumerate(medicines, 1):
        brand = str(item.get("brand") or item.get("name") or "").strip()
        strength = str(item.get("strength") or "").strip()
        dosage = _dosage_to_bangla(str(item.get("dosage") or "").strip())
        timing = str(item.get("timing") or "").strip()
        duration = str(item.get("duration") or "").strip()
        name_part = f"{brand} {strength}".strip()
        segs = [s for s in (f"{idx} নম্বর ওষুধ {name_part}", dosage, timing, duration) if s]
        lines.append(" — ".join(segs) + "।")
    lines.append("ডাক্তারের পরামর্শ অনুযায়ী ওষুধ খাবেন।")
    return " ".join(lines)


_LINE_PREFIX_RE = re.compile(r"^\s*(?:rx[:.\s]*|\d+[.)\]]\s*|[-*\u2022]\s*)", flags=re.IGNORECASE)
_META_LINE_RE = re.compile(
    r"^\s*(?:patient|name|age|sex|gender|date|doctor|dr\.?|clinic|c/c|o/e|dx|adv|advice|"
    r"রোগী|রোগীর\s*নাম|বয়স|তারিখ|ডা\.|চিকিৎসক)\s*[:\-]",
    flags=re.IGNORECASE,
)
_FORM_PREFIX_RE = re.compile(
    r"^(?:tab\.?|tablet|cap\.?|capsule|syp\.?|syrup|susp\.?|suspension|inj\.?|injection|"
    r"drops?|oint\.?|ointment|cream|gel|spray|inhaler|powder|lotion|shampoo|"
    r"eye\s*drops?|ear\s*drops?|nasal\s*(?:spray|drops?))\s+",
    flags=re.IGNORECASE,
)
_DOSAGE_LINE_RE = re.compile(
    r"(?<![A-Za-z0-9\u0980-\u09ff])"
    r"([0-4০-৪](?:\.[05৫])?\s*\+\s*[0-4০-৪](?:\.[05৫])?\s*\+\s*[0-4০-৪](?:\.[05৫])?"
    r"|(?:OD|BD|TDS|QID|SOS|HS))"
    r"(?![A-Za-z0-9\u0980-\u09ff])"
)
_TIMING_LINE_RE = re.compile(
    unicodedata.normalize(
        "NFC",
        r"(?:রাতে\s+ঘুমানোর\s+আগে|খাওয়ার\s+আগে|খাওয়ার\s+পর|খাবার\s+আগে|খাবার\s+পর|খালি\s+পেটে|ভরা\s+পেটে|"
        r"ঘুমানোর\s+আগে|before\s+meals?|after\s+meals?|before\s+food|after\s+food|empty\s+stomach|"
        r"at\s+bedtime|with\s+food)",
    ),
    flags=re.IGNORECASE,
)
_DURATION_LINE_RE = re.compile(
    unicodedata.normalize(
        "NFC",
        r"(?:(?:for\s+)?[0-9০-৯]+\s*(?:দিন|সপ্তাহ|মাস|days?|weeks?|months?)|চলবে)",
    ),
    flags=re.IGNORECASE,
)


def _strip_json_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _parse_prescription_text_line(raw_line: str) -> dict[str, str] | None:
    line = unicodedata.normalize("NFC", " ".join(str(raw_line or "").strip().split()))
    if not line or line.lower() in {"rx", "rx:", "rx."}:
        return None
    if _META_LINE_RE.match(line):
        return None
    cleaned = _LINE_PREFIX_RE.sub("", line).strip()
    if not cleaned:
        return None

    dosage = ""
    if m_dos := _DOSAGE_LINE_RE.search(cleaned):
        dosage = re.sub(r"\s+", "", m_dos.group(1))
        cleaned = (cleaned[: m_dos.start()] + " " + cleaned[m_dos.end() :]).strip()

    timing = ""
    if m_tim := _TIMING_LINE_RE.search(cleaned):
        timing = " ".join(m_tim.group(0).split())
        cleaned = (cleaned[: m_tim.start()] + " " + cleaned[m_tim.end() :]).strip()

    duration = ""
    if m_dur := _DURATION_LINE_RE.search(cleaned):
        dur_raw = " ".join(m_dur.group(0).split())
        duration = re.sub(r"^for\s+", "", dur_raw, flags=re.IGNORECASE).strip()
        cleaned = (cleaned[: m_dur.start()] + " " + cleaned[m_dur.end() :]).strip()

    cleaned = re.sub(r"[\(\)\[\]\|,;]+", " ", cleaned)
    cleaned = re.sub(r"(?:^|\s)[\-\u2013\u2014]+(?:\s|$)", " ", cleaned)
    cleaned = " ".join(cleaned.strip(" .:-").split())
    if not cleaned:
        return None

    form_hint = ""
    if m_form := _FORM_PREFIX_RE.match(cleaned):
        form_hint = m_form.group(0).strip().rstrip(".")
        remainder = cleaned[m_form.end() :].strip()
        if remainder:
            cleaned = remainder

    return {
        "brand": cleaned,
        "form": form_hint,
        "dosage": dosage,
        "timing": timing,
        "duration": duration,
    }


def _coerce_prescription_items(raw_text_or_json: str | dict[str, Any] | list[Any] | None) -> tuple[str, str, list[dict[str, Any]]]:
    doc_type = "prescription"
    if raw_text_or_json is None:
        return "empty", doc_type, []

    payload: Any = raw_text_or_json
    source_format = "text"

    if isinstance(payload, str):
        stripped = unicodedata.normalize("NFC", payload).strip()
        if not stripped:
            return "empty", doc_type, []
        candidate = _strip_json_fences(stripped)
        if candidate.startswith(("{", "[")):
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, (dict, list)):
                    payload = parsed
                    source_format = "json_str"
            except Exception:
                pass
        if isinstance(payload, str):
            items: list[dict[str, Any]] = []
            for raw_ln in stripped.splitlines():
                parsed_ln = _parse_prescription_text_line(raw_ln)
                if parsed_ln is not None:
                    items.append(parsed_ln)
            return ("text" if items else "empty"), doc_type, items

    if isinstance(payload, dict):
        if source_format != "json_str":
            source_format = "dict"
        doc_type = str(payload.get("doc_type") or "prescription")
        if "medicines" in payload:
            meds = payload.get("medicines")
            if not isinstance(meds, list):
                raise ValueError("Field 'medicines' must be a list")
            raw_list = meds
        elif "brand" in payload or "name" in payload:
            raw_list = [payload]
        elif not payload:
            return "empty", doc_type, []
        else:
            raw_list = []
    elif isinstance(payload, list):
        if source_format != "json_str":
            source_format = "list"
        raw_list = payload
    else:
        raise ValueError(f"Unsupported prescription input type: {type(raw_text_or_json).__name__}")

    normalized_items: list[dict[str, Any]] = []
    for elem in raw_list:
        if isinstance(elem, dict):
            normalized_items.append(elem)
        elif isinstance(elem, str):
            parsed_ln = _parse_prescription_text_line(elem)
            if parsed_ln is not None:
                normalized_items.append(parsed_ln)
        else:
            raise ValueError("Each prescription item must be a dict or string")
    return (source_format if normalized_items else "empty"), doc_type, normalized_items


def extract_and_ground_prescription(
    raw_text_or_json: str | dict[str, Any] | list[Any],
    *,
    min_confidence: float = 0.62,
) -> dict[str, Any]:
    """Extract medicines from structured JSON or raw OCR text and ground against BD_MEDICINES."""
    threshold = max(0.0, min(1.0, float(min_confidence)))
    source_format, doc_type, raw_items = _coerce_prescription_items(raw_text_or_json)

    grounded: list[dict[str, Any]] = []
    unmatched: list[dict[str, Any]] = []
    all_items: list[dict[str, Any]] = []

    for item in raw_items:
        raw_name = unicodedata.normalize("NFC", str(item.get("brand") or item.get("name") or "").strip())
        query_name = raw_name
        if m_form := _FORM_PREFIX_RE.match(query_name):
            stripped_q = query_name[m_form.end() :].strip()
            if stripped_q:
                query_name = stripped_q
        explicit_strength = str(item.get("strength") or "").strip()
        if explicit_strength and explicit_strength.lower() not in query_name.lower():
            query_for_match = f"{query_name} {explicit_strength}".strip()
        else:
            query_for_match = query_name

        grounding = verify_and_ground_medicine(query_for_match)
        conf = float(grounding.get("confidence", 0.0))
        entry = grounding.get("entry")
        is_matched = bool(entry is not None and conf >= threshold)

        dosage = str(item.get("dosage") or "").strip()
        timing = str(item.get("timing") or "").strip()
        duration = str(item.get("duration") or "").strip()

        if is_matched and isinstance(entry, dict):
            rec = {
                "raw_name": raw_name,
                "brand": entry["brand"],
                "generic": str(item.get("generic") or entry["generic"]).strip(),
                "strength": str(explicit_strength or entry["strength"]).strip(),
                "form": str(item.get("form") or entry["form"]).strip(),
                "category": BD_MEDICINE_CATEGORIES.get(entry["brand"], "Other"),
                "dosage": dosage,
                "timing": timing,
                "duration": duration,
                "matched": True,
                "confidence": conf,
                "grounding": {**grounding, "matched": True},
            }
            grounded.append(rec)
            all_items.append(rec)
        else:
            rec = {
                "raw_name": raw_name,
                "brand": raw_name,
                "generic": str(item.get("generic") or "").strip(),
                "strength": explicit_strength,
                "form": str(item.get("form") or "").strip(),
                "category": "Unmatched",
                "dosage": dosage,
                "timing": timing,
                "duration": duration,
                "matched": False,
                "confidence": conf,
                "grounding": {**grounding, "matched": False},
            }
            unmatched.append(rec)
            all_items.append(rec)

    total_items = len(all_items)
    matched_count = len(grounded)
    match_rate = round(float(matched_count) / float(total_items), 4) if total_items > 0 else 0.0
    spoken_bangla = unicodedata.normalize("NFC", schedule_to_spoken_bangla(grounded))

    return {
        "status": "ok",
        "doc_type": doc_type,
        "source_format": source_format,
        "min_confidence": threshold,
        "total_items": total_items,
        "matched_count": matched_count,
        "unmatched_count": len(unmatched),
        "match_rate": match_rate,
        "grounded": grounded,
        "unmatched": unmatched,
        "medicines": all_items,
        "spoken_bangla": spoken_bangla,
    }


__all__ = [
    "BD_DOSAGE_PATTERNS",
    "BD_DURATIONS",
    "BD_MEDICINES",
    "BD_MEDICINE_CATEGORIES",
    "BD_TIMINGS",
    "extract_and_ground_prescription",
    "schedule_to_spoken_bangla",
    "verify_and_ground_medicine",
]
