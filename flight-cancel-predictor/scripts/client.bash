curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "records": [
      {"segment":"SHA-PEK","seatNum":180,"advDays":7,"bkdNum":120,"loadFactor":66.7,"tktPrice":980,"compPrice":920,"priceDiff":60,"estIncome":100000,"estCost":70000,"estMargContr":30000,"hasPolicy":true,"isExclusive":false,"loadFactorYoY":5.0,"loadFactorMoM":2.0,"loadFactorT7":62.0,"loadFactorT15":60.0,"execRateYoY":98.0,"execRateMoM":0.5,"cancelRateT30":1.2,"cancelRateYoY":1.0},
      {"segment":"CAN-CTU","seatNum":150,"advDays":1,"bkdNum":30,"loadFactor":20.0,"tktPrice":500,"compPrice":520,"priceDiff":-20,"estIncome":20000,"estCost":30000,"estMargContr":-10000,"hasPolicy":false,"isExclusive":true,"loadFactorYoY":-10.0,"loadFactorMoM":-5.0,"loadFactorT7":35.0,"loadFactorT15":40.0,"execRateYoY":90.0,"execRateMoM":-2.0,"cancelRateT30":10.0,"cancelRateYoY":8.0}
    ]
  }'