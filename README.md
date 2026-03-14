# Diabetic REtinopathy Detection

##Running commands 

cd ~/dbr_detection/backend
python3 -m uvicorn app:app --host 0.0.0.0 --port 8080

cd ~/dbr_detection/frontend
python3 -m http.server 3000

##suggestion

keep running both in different terminals then only the app works